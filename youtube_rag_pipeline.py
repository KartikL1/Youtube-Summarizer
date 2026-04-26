import os
import json
import re
import sqlite3
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from tqdm import tqdm
import yt_dlp
from faster_whisper import WhisperModel
import faiss
from sentence_transformers import SentenceTransformer
import google.generativeai as genai


class DatabaseManager:
    def __init__(self, db_path: str = "./youtube_rag.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_database()

    def _init_database(self):
        cursor = self.conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS videos (
                video_id TEXT PRIMARY KEY,
                url TEXT NOT NULL,
                title TEXT,
                transcript TEXT,
                processed_date TEXT,
                duration_seconds REAL,
                status TEXT DEFAULT 'complete'
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id TEXT,
                chunk_text TEXT,
                chunk_index INTEGER,
                start_time REAL,
                end_time REAL,
                embedding BLOB,
                FOREIGN KEY (video_id) REFERENCES videos (video_id)
            )
        """)

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_video_id ON chunks(video_id)")
        self.conn.commit()

    def save_video(self, video_id, url, title, transcript, duration):
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO videos
            (video_id, url, title, transcript, processed_date, duration_seconds, status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            video_id,
            url,
            title,
            transcript,
            datetime.now().isoformat(),
            duration,
            "complete"
        ))
        self.conn.commit()

    def save_chunks(self, video_id: str, chunks_data: List[Dict]):
        cursor = self.conn.cursor()

        cursor.execute("DELETE FROM chunks WHERE video_id = ?", (video_id,))

        for chunk_data in chunks_data:
            cursor.execute("""
                INSERT INTO chunks
                (video_id, chunk_text, chunk_index, start_time, end_time, embedding)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                video_id,
                chunk_data["text"],
                chunk_data["index"],
                chunk_data["start_time"],
                chunk_data["end_time"],
                pickle.dumps(chunk_data["embedding"])
            ))

        self.conn.commit()

    def get_video(self, video_id: str) -> Optional[Dict]:
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT video_id, url, title, transcript, processed_date, duration_seconds, status
            FROM videos WHERE video_id = ?
        """, (video_id,))
        row = cursor.fetchone()

        if not row:
            return None

        return {
            "video_id": row[0],
            "url": row[1],
            "title": row[2],
            "transcript": row[3],
            "processed_date": row[4],
            "duration_seconds": row[5],
            "status": row[6] or "complete"
        }

    def get_all_videos(self) -> List[Dict]:
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT video_id, url, title, processed_date, status
            FROM videos
            ORDER BY processed_date DESC
        """)

        return [
            {
                "video_id": row[0],
                "url": row[1],
                "title": row[2],
                "processed_date": row[3],
                "status": row[4] or "complete"
            }
            for row in cursor.fetchall()
        ]

    def get_chunks(self, video_id: str) -> List[Dict]:
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT chunk_text, chunk_index, start_time, end_time, embedding
            FROM chunks
            WHERE video_id = ?
            ORDER BY chunk_index
        """, (video_id,))

        chunks = []
        for row in cursor.fetchall():
            chunks.append({
                "text": row[0],
                "index": row[1],
                "start_time": row[2],
                "end_time": row[3],
                "embedding": pickle.loads(row[4])
            })

        return chunks

    def video_exists(self, video_id: str) -> bool:
        cursor = self.conn.cursor()
        cursor.execute("SELECT 1 FROM videos WHERE video_id = ?", (video_id,))
        return cursor.fetchone() is not None

    def close(self):
        if self.conn:
            self.conn.close()


class YouTubeRAGPipeline:
    def __init__(
        self,
        api_key: str,
        output_dir: str = "./rag_data",
        use_gpu: bool = False,
        whisper_model: str = "base"
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        self.use_gpu = use_gpu
        self.whisper_model_name = whisper_model

        self.db = DatabaseManager()

        genai.configure(api_key=api_key)
        self.llm = self._init_llm()

        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.embedding_dim = 384

        device = "cuda" if use_gpu else "cpu"
        compute_type = "float16" if use_gpu else "int8"

        device = "cuda" if use_gpu else "cpu"
        compute_type = "float16" if use_gpu else "int8"

        self.whisper_model = WhisperModel(
            whisper_model,
            device=device,
            compute_type=compute_type
        )

    def _init_llm(self):
        models = [
            "gemini-2.5-flash",   # primary
            "gemini-2.5-pro",     # fallback
            "gemini-pro"          # last fallback (always works)
        ]

        for model in models:
            try:
                llm = genai.GenerativeModel(model)
                print(f"Using model: {model}")
                return llm
            except Exception:
                continue

        raise Exception("No working Gemini model found")

    def process_video(self, video_url: str) -> bool:
        return self.process_video_in_batches(video_url)

    def process_video_in_batches(self, video_url: str, batch_size: int = 50) -> bool:
        try:
            video_id = self._extract_video_id(video_url)
        except ValueError as e:
            print(e)
            return False

        if self.db.video_exists(video_id):
            print("Video already processed.")
            return True

        download_result = self.download_audio(video_url)

        if not download_result:
            return False

        audio_path, title, duration = download_result

        transcript, segments = self.transcribe_with_timestamps(audio_path)

        if not transcript or not segments:
            return False

        chunks = self.semantic_chunking(segments)

        chunks_data = []

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            texts = [chunk["text"] for chunk in batch]

            embeddings = self.embedding_model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=True
            )

            for j, chunk in enumerate(batch):
                chunks_data.append({
                    "text": chunk["text"],
                    "index": i + j,
                    "start_time": chunk["start_time"],
                    "end_time": chunk["end_time"],
                    "embedding": embeddings[j]
                })

        self.db.save_video(video_id, video_url, title, transcript, duration)
        self.db.save_chunks(video_id, chunks_data)

        return True

    def download_audio(self, video_url: str) -> Optional[Tuple[str, str, float]]:
        video_id = self._extract_video_id(video_url)
        audio_path = self.output_dir / f"{video_id}.mp3"

        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": str(self.output_dir / f"{video_id}.%(ext)s"),
            "quiet": True,
            "no_warnings": True,
            "postprocessors": [{
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }]
        }

        try:
            if audio_path.exists():
                with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
                    info = ydl.extract_info(video_url, download=False)
                    title = info.get("title", "Unknown Title")
                    duration = info.get("duration", 0)
                return str(audio_path), title, duration

            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(video_url, download=True)
                title = info.get("title", "Unknown Title")
                duration = info.get("duration", 0)

            return str(audio_path), title, duration

        except Exception as e:
            print(f"Download error: {e}")
            return None

    def transcribe_with_timestamps(self, audio_path: str) -> Tuple[str, List[Dict]]:
        transcript_path = Path(audio_path).with_suffix(".json")

        if transcript_path.exists():
            with open(transcript_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data["full_text"], data["segments"]

        segments_data = []
        full_text = ""

        try:
            segments, _ = self.whisper_model.transcribe(
                audio_path,
                beam_size=5,
                language="en",
                vad_filter=True
            )

            for segment in tqdm(segments, desc="Transcribing"):
                text = segment.text.strip()

                if text:
                    segments_data.append({
                        "text": text,
                        "start": segment.start,
                        "end": segment.end
                    })
                    full_text += text + " "

            full_text = full_text.strip()

            with open(transcript_path, "w", encoding="utf-8") as f:
                json.dump({
                    "full_text": full_text,
                    "segments": segments_data
                }, f, indent=2)

            return full_text, segments_data

        except Exception as e:
            print(f"Transcription error: {e}")
            return "", []

    def semantic_chunking(self, segments: List[Dict], max_words: int = 450) -> List[Dict]:
        chunks = []

        current_text = ""
        current_start = None
        current_end = None
        current_words = 0

        for segment in segments:
            text = segment["text"]
            words = len(text.split())

            if current_start is None:
                current_start = segment["start"]

            if current_words + words > max_words and current_text:
                chunks.append({
                    "text": current_text.strip(),
                    "start_time": current_start,
                    "end_time": current_end
                })

                current_text = text
                current_start = segment["start"]
                current_end = segment["end"]
                current_words = words

            else:
                current_text += " " + text
                current_end = segment["end"]
                current_words += words

        if current_text.strip():
            chunks.append({
                "text": current_text.strip(),
                "start_time": current_start,
                "end_time": current_end
            })

        return chunks

    def retrieve(self, query: str, video_id: Optional[str] = None, top_k: int = 5) -> List[Dict]:
        return self.retrieve_with_reranking(query, video_id=video_id, final_k=top_k)

    def retrieve_with_reranking(
        self,
        query: str,
        video_id: Optional[str] = None,
        top_k: int = 15,
        final_k: int = 5
    ) -> List[Dict]:

        if not video_id:
            return []

        chunks = self.db.get_chunks(video_id)

        if not chunks:
            return []

        embeddings = np.array([chunk["embedding"] for chunk in chunks], dtype="float32")

        index = faiss.IndexFlatL2(self.embedding_dim)
        index.add(embeddings)

        query_embedding = self.embedding_model.encode(
            [query],
            convert_to_numpy=True
        ).astype("float32")

        distances, indices = index.search(query_embedding, min(top_k, len(chunks)))

        results = []

        for idx in indices[0][:final_k]:
            results.append(chunks[idx])

        return results

    def answer(self, query: str, context_chunks: List[Dict]) -> str:
        return self.generate_answer_with_citations(query, context_chunks)

    def generate_answer_with_citations(self, query: str, context_chunks: List[Dict]) -> str:
        if not context_chunks:
            return "No relevant context found."

        context_text = ""

        for chunk in context_chunks:
            start = self._format_timestamp(chunk["start_time"])
            end = self._format_timestamp(chunk["end_time"])

            context_text += f"\n[Time: {start} - {end}]\n{chunk['text']}\n"

        prompt = f"""
You are a YouTube video Q&A assistant.

Answer the question only using the provided transcript context.

Context:
{context_text}

Question:
{query}

Instructions:
- Give a clear answer.
- Mention useful timestamps when relevant.
- If answer is not available in context, say that the video context does not contain enough information.

Answer:
"""

        try:
            response = self.llm.generate_content(prompt)
            return response.text

        except Exception as e:
            return f"Error generating answer: {e}"

    def summarise(self, video_id: str) -> str:
        video = self.db.get_video(video_id)

        if not video:
            return "Video not found."

        return self._generate_summary(video["transcript"])

    def summarize(self, video_id: str) -> str:
        return self.summarise(video_id)

    def _generate_summary(self, transcript: str) -> str:
        transcript = transcript[:15000]

        prompt = f"""
Summarize this YouTube video transcript.

Include:
1. Main topic
2. Key points
3. Important takeaways
4. Short conclusion

Transcript:
{transcript}

Summary:
"""

        try:
            response = self.llm.generate_content(prompt)
            return response.text

        except Exception as e:
            return f"Error generating summary: {e}"

    @staticmethod
    def _format_timestamp(seconds: float) -> str:
        if seconds is None:
            return "0:00"

        seconds = int(seconds)
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        secs = seconds % 60

        if hours:
            return f"{hours}:{minutes:02d}:{secs:02d}"

        return f"{minutes}:{secs:02d}"

    @staticmethod
    def _extract_video_id(url: str) -> str:
        patterns = [
            r"(?:v=)([0-9A-Za-z_-]{11})",
            r"(?:youtu\.be/)([0-9A-Za-z_-]{11})",
            r"(?:embed/)([0-9A-Za-z_-]{11})",
            r"^([0-9A-Za-z_-]{11})$"
        ]

        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)

        raise ValueError("Invalid YouTube URL")

    def close(self):
        self.db.close()


ImprovedYouTubeRAG = YouTubeRAGPipeline
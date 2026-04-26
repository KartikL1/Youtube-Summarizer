#!/usr/bin/env python3
"""
Batch processing script for multiple YouTube videos
Allows processing multiple videos and saving their vector stores
"""

import os
import json
import pickle
from pathlib import Path
from youtube_rag_pipeline import YouTubeRAGPipeline


class BatchProcessor:
    """Process multiple YouTube videos and save vector stores"""
    
    def __init__(self, api_key: str, output_dir: str = "./batch_data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.api_key = api_key
    
    def process_video_list(self, video_urls: list):
        """Process multiple videos and save their vector stores
        
        Args:
            video_urls: List of YouTube video URLs
        """
        results = []
        
        for idx, url in enumerate(video_urls, 1):
            print(f"\n{'='*60}")
            print(f"Processing video {idx}/{len(video_urls)}")
            print(f"{'='*60}")
            
            try:
                # Create new pipeline for each video
                pipeline = YouTubeRAGPipeline(
                    api_key=self.api_key,
                    output_dir=str(self.output_dir / f"video_{idx}")
                )
                
                # Process video
                success = pipeline.process_video(url)
                
                if success:
                    # Save the vector store
                    self._save_pipeline(pipeline, f"video_{idx}")
                    results.append({"url": url, "status": "success"})
                else:
                    results.append({"url": url, "status": "failed"})
                    
            except Exception as e:
                print(f"Error processing {url}: {e}")
                results.append({"url": url, "status": "error", "error": str(e)})
        
        # Save results summary
        self._save_results(results)
        return results
    
    def _save_pipeline(self, pipeline: YouTubeRAGPipeline, name: str):
        """Save pipeline state to disk"""
        save_dir = self.output_dir / name
        save_dir.mkdir(exist_ok=True)
        
        # Save FAISS index
        import faiss
        faiss.write_index(pipeline.index, str(save_dir / "index.faiss"))
        
        # Save chunks and metadata
        with open(save_dir / "chunks.pkl", 'wb') as f:
            pickle.dump({
                'chunks': pipeline.chunks,
                'metadata': pipeline.metadata
            }, f)
        
        print(f"✓ Saved vector store for {name}")
    
    def _save_results(self, results: list):
        """Save processing results"""
        with open(self.output_dir / "batch_results.json", 'w') as f:
            json.dump(results, indent=2, fp=f)
        
        print(f"\n{'='*60}")
        print("Batch Processing Summary")
        print(f"{'='*60}")
        print(f"Total videos: {len(results)}")
        print(f"Successful: {sum(1 for r in results if r['status'] == 'success')}")
        print(f"Failed: {sum(1 for r in results if r['status'] != 'success')}")
        print(f"\nResults saved to: {self.output_dir / 'batch_results.json'}")


def load_saved_pipeline(save_dir: str, api_key: str) -> YouTubeRAGPipeline:
    """Load a previously saved pipeline
    
    Args:
        save_dir: Directory where pipeline was saved
        api_key: Gemini API key
        
    Returns:
        Loaded pipeline ready for Q&A
    """
    import faiss
    
    save_path = Path(save_dir)
    if not save_path.exists():
        raise ValueError(f"Save directory not found: {save_dir}")
    
    # Create new pipeline
    pipeline = YouTubeRAGPipeline(api_key=api_key)
    
    # Load FAISS index
    pipeline.index = faiss.read_index(str(save_path / "index.faiss"))
    
    # Load chunks and metadata
    with open(save_path / "chunks.pkl", 'rb') as f:
        data = pickle.load(f)
        pipeline.chunks = data['chunks']
        pipeline.metadata = data['metadata']
    
    print(f"✓ Loaded pipeline from {save_dir}")
    return pipeline


def main():
    """Main entry point for batch processing"""
    print("="*60)
    print("YouTube RAG - Batch Processor")
    print("="*60)
    
    # Get API key
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        api_key = input("\nEnter your Gemini API key: ").strip()
    
    # Get video URLs
    print("\nEnter YouTube video URLs (one per line, empty line to finish):")
    video_urls = []
    while True:
        url = input().strip()
        if not url:
            break
        video_urls.append(url)
    
    if not video_urls:
        print("No videos provided")
        return
    
    # Process videos
    processor = BatchProcessor(api_key=api_key)
    results = processor.process_video_list(video_urls)
    
    # Ask if user wants to do Q&A on any video
    print("\nWould you like to do Q&A on any processed video? (y/n)")
    if input().strip().lower() == 'y':
        successful = [i for i, r in enumerate(results, 1) if r['status'] == 'success']
        if successful:
            print(f"\nAvailable videos: {successful}")
            video_num = int(input("Enter video number: "))
            
            pipeline = load_saved_pipeline(
                f"./batch_data/video_{video_num}",
                api_key
            )
            pipeline.interactive_qa()


if __name__ == "__main__":
    main()
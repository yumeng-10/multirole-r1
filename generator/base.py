from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List, Tuple
from PIL import Image
import base64
from io import BytesIO
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import ProcessPoolExecutor
import logging
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

def get_base_url(model_name):
    if "DeepSeek-R1-Distill-Qwen-7B" in model_name:
        base_url = "http://0.0.0.0:13329/v1"
    elif "DeepSeek-R1-Distill-Llama-8B" in model_name:
        base_url = "http://0.0.0.0:13339/v1"
    elif "DeepSeek-R1-Distill-Qwen-14B" in model_name:
        base_url = "http://0.0.0.0:13341/v1"
    elif "Skywork-o1-Open-Llama-3.1-8B" in model_name:
        base_url = "http://0.0.0.0:13336/v1"
    elif "Qwen3-8B" in model_name:
        base_url = "http://0.0.0.0:13342/v1"
    elif "ds-qwen-7b-consistency-sampling" in model_name:
        base_url = "http://0.0.0.0:14000/v1"
    elif "ds-llama-8b-consistency-sampling" in model_name:
        base_url = "http://0.0.0.0:14001/v1"
    elif "qwen-8b-consistency-sampling" in model_name:
        base_url = "http://0.0.0.0:14002/v1"
    elif "ds-qwen-14b-consistency-sampling" in model_name:
        base_url = "http://0.0.0.0:14003/v1"
    elif "ds-qwen-7b-hinted-sampling" in model_name:
        base_url = "http://0.0.0.0:14004/v1"
    elif "ds-llama-8b-hinted-sampling" in model_name:
        base_url = "http://0.0.0.0:14005/v1"
    elif "qwen-8b-hinted-sampling" in model_name:
        base_url = "http://0.0.0.0:14006/v1"
    elif "ds-qwen-14b-hinted-sampling" in model_name:
        base_url = "http://0.0.0.0:14007/v1"
    elif "ds-qwen-7b-dpo" in model_name:
        base_url = "http://0.0.0.0:14008/v1"
    elif "ds-llama-8b-dpo" in model_name:
        base_url = "http://0.0.0.0:14009/v1"
    elif "qwen-8b-dpo" in model_name:
        base_url = "http://0.0.0.0:14010/v1"
    elif "ds-qwen-14b-dpo" in model_name:
        base_url = "http://0.0.0.0:14011/v1"
    else:
        exit("Wrong model name")
    return base_url

class BaseGenerator(ABC):
    def __init__(self, model_name):
        """Initialize the generator with configuration."""
        self.model = model_name
        
        self.client = OpenAI(
            api_key="EMPTY",
            base_url=get_base_url(model_name),
            
        )
        # self.model = "model"
        self.batch_size = 64 if "Skywork" not in model_name else 32

    @abstractmethod
    def _prepare_prompts_for_batch(self, **kwargs) -> Any:
        """Prepare messages for the different API call."""
        pass
    
    def _generate_single(self, prompt: str, request_id: Optional[str], **kwargs ) -> Tuple[str, Optional[str]]:
        """Generate a single response with optional request ID for tracking."""

        try:
            response = self.client.completions.create(
                model=self.model,
                prompt=prompt,
                **kwargs
            )
            # print("model paras:", kwargs)
            return (response.choices[0].text, request_id), response.usage.completion_tokens 
        except Exception as e:
            logger.error(f"Error generating response for request {request_id}: {str(e)}")
            raise
    
    def generate_batch(self, prompt_list: List[Tuple[str, Optional[str]]]) -> List[Tuple[str, Optional[str]]]:
        """Generate responses for a batch of messages using ThreadPoolExecutor with context manager."""
        results = []
        future_to_idx = {}
        
        # with ThreadPoolExecutor(max_workers=self.batch_size) as executor:
        with ThreadPoolExecutor(max_workers=self.batch_size) as executor:
        # with ProcessPoolExecutor(max_workers=self.batch_size) as executor:
            # Submit all tasks to the executor
            for idx, (prompt, request_id) in enumerate(prompt_list):
                future = executor.submit(self._generate_single, prompt, request_id)
                future_to_idx[future] = idx
            
            # Process futures as they complete with progress bar
            with tqdm(total=len(future_to_idx), desc="Generating responses") as pbar:
                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    try:
                        result = future.result()
                        results.append(result)
                    except Exception as e:
                        request_id = prompt_list[idx][1]
                        logger.error(f"Error in batch generation for request {request_id}: {str(e)}")
                        results.append((str(e), request_id))
                    pbar.update(1)
        
        # Sort results to maintain original order
        if all(r[1] is not None for r in results):
            results.sort(key=lambda x: next(i for i, (_, rid) in enumerate(prompt_list) if rid == x[1]))
            
        return results
    
    @abstractmethod
    def generate(self, **kwargs) -> Any:
        """Generate content based on input."""
        pass
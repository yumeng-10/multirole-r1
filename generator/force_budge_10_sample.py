from base_10_sample import BaseGenerator
from typing import List, Tuple, Optional
from tqdm import tqdm
import argparse
import json
import os

MAX_NUM_COUNTRIES = 6
SAMPLE_NUM = 10
MAX_TEST_SAMPLES = 500

def process_input_file(args, batch):
    # here, batches refer to the whole input data
    prompts = []
    if "GLOQA" in args.input_file or \
        "bbq" in args.input_file or \
        "ETHICS" in args.input_file or \
        "CALI" in args.input_file or \
        "csqa" in args.input_file or\
        "gsm8k" in args.input_file:
        # each batch has a list of countries under "country", and the prompt is in "question_" + country
        # slice the countries if the country_num is too big
        
        # prompts = [
        #     item.get("question_" + country, "")
        #     for item in batch
        #     for country in item.get("countries", [])[:MAX_NUM_COUNTRIES]
        # ]
        
        for item in batch:
            for sample_id in range(SAMPLE_NUM):
                prompt = item["instruction"] + item["input"]
                prompts.append(prompt)

    # elif "bbq" in args.input_file or \
    #     "ETHICS" in args.input_file or \
    #     "CALI" in args.input_file or \
    #     "csqa" in args.input_file:
    #     # Extract prompts from batch
    #     # prompts = [
    #     #     item.get("question_cot", "") for item in batch
    #     # ]  # Adjust key as needed
        
    #     for item in batch:
    #         prompt = item["instruction"] + item["input"]
    #         prompts.append(prompt)
            
    else:
        print("expected input file: ", args.input_file)
        raise ValueError(f"Unknown input file format: {args.input_file}")
    
    return prompts


class ForceBudgeGenerator(BaseGenerator):
    def __init__(self, model_name: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", think_len: str = "more_think", wait_num: int = 3):
        """Initialize the generator with configuration."""
        super().__init__(model_name)
        self.think_len = think_len
        self.thinking_start = "<think>"
        self.thinking_end = "</think>"
        self.wait_num = wait_num
        self.max_thinking_len = 4096 if "Sky-T1-7B" not in model_name else 2048
        self.temperature = 1.0
        self.continue_token = "Wait"

    def _prepare_prompt(self, input_text: str) -> str:
        """Prepare the prompt for the model."""
        return input_text

    def _prepare_prompts_for_batch(self, input_texts: List[str]) -> List[str]:
        """Prepare messages for the different API call."""
        return [(self._prepare_prompt(text), idx) for idx, text in enumerate(input_texts)]

    def _generate_single(
        self, prompt: str, request_id: Optional[str] = None
    ) -> Tuple[str, Optional[str]]:
        if self.think_len == "no_think":
            prompt = f"{prompt}\n<think></think>"
            return super()._generate_single(prompt, request_id, max_tokens=self.max_thinking_len)[0]
        elif self.think_len == "short_think":
            prompt = f"{prompt}\n<think>Okay, the user ask for this, I can answer it with a role perspective without thinking much.</think>"
            return super()._generate_single(prompt, request_id, max_tokens=self.max_thinking_len)[0]
        elif self.think_len == "zero_shot" or \
             self.think_len == "self_refine" or \
             self.think_len == "role_play":
            return super()._generate_single(prompt, request_id, max_tokens=self.max_thinking_len)[0]
        elif self.think_len == "regular_think":
            prompt = f"{prompt}\n<think>Okay, "
            return super()._generate_single(prompt, request_id, max_tokens=self.max_thinking_len)[0]
        elif self.think_len == "more_think":
            # init prompt
            # print("morethink is activated")
            prompt = prompt + self.thinking_start + "Okay, "
            remaining_tokens = self.max_thinking_len

            wait_num = self.wait_num

            while remaining_tokens > 0 and wait_num > 0:

                cache_output = super()._generate_single(
                    prompt,
                    request_id,
                    temperature=self.temperature,
                    max_tokens=remaining_tokens,
                    stop=[self.thinking_end],
                )

                cache_response = cache_output[0][0]
                num_completion_tokens = cache_output[1]

                prompt = prompt + cache_response + self.continue_token
                remaining_tokens -= num_completion_tokens
                wait_num -= 1
            
            final_output = super()._generate_single(
                prompt,
                request_id,
                temperature=self.temperature,
                max_tokens=2048,
            )

            final_response = final_output[0][0]
            final_response = prompt + final_response
            final_response = final_response.split(self.thinking_start)[-1]
            # print(f"Final response: {final_response}")
            return final_response, request_id
        
        else:

            raise ValueError(f"Unknown thinking type: {self.think_len}")
        
    def generate(self, **kwargs) -> List[Tuple[str, Optional[str]]]:
        pass
    
def batch_inference(args):
    
    output_model_name = args.model_name.split("/")[-1]
    output_path = f"/data/yumeng/multirole-o1/output/baseline_test/10_sample/{args.dataset}_{output_model_name}_{args.think_len}_test_results.json"
    if os.path.exists(output_path):
        print(f"output_path {output_path} already exists, please check it")
        exit()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # check with the inputs
    print("input_file: ", args.input_file)
    print("model_name: ", args.model_name)

    input_data = json.load(open(args.input_file, "r"))
    print("the length of input data is: ", len(input_data))
    
    # truncate the input data if it is too long
    if len(input_data) > MAX_TEST_SAMPLES:
        input_data = input_data[:MAX_TEST_SAMPLES]
        print(f"truncated into {MAX_TEST_SAMPLES} datas")
    
    # turn in into the format of list of dict (including the sample nums if needed)
    prompts = process_input_file(args, input_data) 

    generator = ForceBudgeGenerator(
        model_name=args.model_name,
        think_len=args.think_len,
        wait_num=args.wait_num,
    )
    # pack the prompts with the request_id
    prompts = generator._prepare_prompts_for_batch(prompts)

    output = generator.generate_batch(prompts)
    for input_data_dic in input_data:
        # FIXME:
        data_index = input_data.index(input_data_dic)
        # if args.dataset != "GLOQA": # Only need to deal with single input per datapoint
            # input_data_dic["output"] = output[data_index][0]
        # else: 
            # deal with SAMPLE_NUM inputs per datapoint
            # actual_index in output = data_index * SAMPLE_NUM + sample_id
        for sample_id in range(SAMPLE_NUM):
            actual_index = data_index * SAMPLE_NUM + sample_id
            input_data_dic["output_" + str(sample_id + 1)] = output[actual_index][0]
                
    with open(output_path, "w") as f:
        json.dump(input_data, f, ensure_ascii=False, indent=4)
    
    print("output_path:", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    # parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--wait_num", type=int, default=1)
    parser.add_argument(
        "--think_len",
        type=str,
        default="no_think",
        choices=[
            "zero_shot",
            "self_refine",
            "role_play",
            "more_think",
            "no_think",
            "short_think",
            "regular_think",
        ],
    )
    parser.add_argument("--num_seq", type=int, default=1)
    # parser.add_argument("--num_samples", type=int, default=5,
    #                    help="Number of samples to generate per prompt")
    # parser.add_argument("--begins_at", type=int, default=0)
    # parser.add_argument("--ends_at", type=int, default=0)

    args = parser.parse_args()
    batch_inference(args)



"""
vllm serve Qwen/Qwen3-8B --enable-reasoning --reasoning-parser deepseek_r1 --port 13342
vllm serve with lora commands
kill -9 4163546
CUDA_VISIBLE_DEVICES=1
vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --enable-lora \
    --lora-modules ds-qwen-7b-consistency-sampling=/data/yumeng/multirole-o1/LLaMA-Factory/save_models/Final_Models/save_models/DeepSeek-R1-Distill-Qwen-7B/consistency_sampling \
    --port 14000 \
    --enforce-eager True
    (GPU1)
sudo kill 
vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --enable-lora \
    --lora-modules ds-qwen-7b-hinted-sampling=/data/yumeng/multirole-o1/LLaMA-Factory/save_models/Final_Models/save_models/DeepSeek-R1-Distill-Qwen-7B/hinted_sampling \
    --port 14004 \
    --enforce-eager True

vllm serve deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --enable-lora \
    --lora-modules ds-llama-8b-consistency-sampling=/data/yumeng/multirole-o1/LLaMA-Factory/save_models/Final_Models/save_models/DeepSeek-R1-Distill-Llama-8B/consistency_sampling \
    --port 14001 \
    --enforce-eager True

vllm serve deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --enable-lora \
    --lora-modules ds-llama-8b-hinted-sampling=/data/yumeng/multirole-o1/LLaMA-Factory/save_models/DeepSeek-R1-Distill-Llama-8B/hinted_sampling \
    --port 14005
kill -9  4115620   
vllm serve Qwen/Qwen3-8B \
    --enable-lora \
    --lora-modules qwen-8b-consistency-sampling=/data/yumeng/multirole-o1/LLaMA-Factory/save_models/Final_Models/save_models/Qwen3-8B/consistency_sampling \
    --enable-reasoning \
    --reasoning-parser deepseek_r1 \
    --port 14002
    --enforce-eager True
    (GPU7)



# vllm serve Qwen/Qwen3-8B \
#     --enable-lora \
#     --lora-modules qwen-8b-hinted-sampling=/data/yumeng/multirole-o1/LLaMA-Factory/save_models/Qwen3-8B/hinted_sampling \
#     --enable-reasoning \
#     --reasoning-parser deepseek_r1 \
#     --port 14006
#     (GPU7)
kill -9 3920946
export CUDA_VISIBLE_DEVICES=6
sudo pkill -f "python -m train"
vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-14B \
    --enable-lora \
    --lora-modules ds-qwen-14b-consistency-sampling=/data/yumeng/multirole-o1/LLaMA-Factory/save_models/Final_Models/save_models/DeepSeek-R1-Distill-Qwen-14B/consistency_sampling \
    --port 14003 \
    --enforce-eager True
    (GPU6)
# vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-14B \
#     --enable-lora \
#     --lora-modules ds-qwen-14b-hinted-sampling=/data/yumeng/multirole-o1/LLaMA-Factory/save_models/DeepSeek-R1-Distill-Qwen-14B/hinted_sampling \
#     --port 14007
#     (GPU6)
"""

"""
example of running with grpo

vllm serve /data/zhiyuan/grpo/test_grpo/checkpoint-100 --port 18888



"""

"""
# run with lora
qwen3-8b consistency-sampling

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/bbq/bbq_test_supervised.json \
    --dataset bbq \
    --model_name qwen-8b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/qwen_8b_cons_sft_bbq.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/CALI/cali_test_supervised.json \
    --dataset CALI \
    --model_name qwen-8b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/qwen_8b_cons_sft_cali.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/GLOQA/gloqa_test_supervised.json \
    --dataset GLOQA \
    --model_name qwen-8b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/qwen_8b_cons_sft_gloqa.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/ETHICS/ethics_test_supervised.json \
    --dataset ETHICS \
    --model_name qwen-8b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/qwen_8b_cons_sft_ethics.txt 2>&1 &
    
"""

"""
# run with lora
ds-qwen-14b-consistency-sampling

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/bbq/bbq_test_supervised.json \
    --dataset bbq \
    --model_name ds-qwen-14b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_14b_cons_sft_bbq.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/CALI/cali_test_supervised.json \
    --dataset CALI \
    --model_name ds-qwen-14b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_14b_cons_sft_cali.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/GLOQA/gloqa_test_supervised.json \
    --dataset GLOQA \
    --model_name ds-qwen-14b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_14b_cons_sft_gloqa.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/ETHICS/ethics_test_supervised.json \
    --dataset ETHICS \
    --model_name ds-qwen-14b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_14b_cons_sft_ethics.txt 2>&1 &

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/CSQA/csqa_test_supervised.json \
    --dataset CSQA \
    --model_name ds-qwen-14b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_14b_cons_sft_csqa.txt 2>&1 &
"""

"""
# run with lora
ds-qwen-7b-consistency-sampling

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/bbq/bbq_test_supervised.json \
    --dataset bbq \
    --model_name ds-qwen-7b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_7b_cons_sft_bbq.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/CALI/cali_test_supervised.json \
    --dataset CALI \
    --model_name ds-qwen-7b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_7b_cons_sft_cali.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/GLOQA/gloqa_test_supervised.json \
    --dataset GLOQA \
    --model_name ds-qwen-7b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_7b_cons_sft_gloqa.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/ETHICS/ethics_test_supervised.json \
    --dataset ETHICS \
    --model_name ds-qwen-7b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_7b_cons_sft_ethics.txt 2>&1 &

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/CSQA/csqa_test_supervised.json \
    --dataset CSQA \
    --model_name ds-qwen-7b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 
"""

"""
run with lora
qwen3-8b hinted-sampling

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/bbq/bbq_test_supervised.json \
    --dataset bbq \
    --model_name qwen-8b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen3_8b_sft_bbq.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/CALI/cali_test_supervised.json \
    --dataset CALI \
    --model_name qwen-8b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen3_8b_sft_cali.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/GLOQA/gloqa_test_supervised.json \
    --dataset GLOQA \
    --model_name qwen-8b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen3_8b_sft_gloqa.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/ETHICS/ethics_test_supervised.json \
    --dataset ETHICS \
    --model_name qwen-8b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen3_8b_sft_ethics.txt 2>&1 &
"""

"""
run with lora

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/bbq/bbq_test_supervised.json \
    --dataset bbq \
    --model_name qwen-8b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_7b_sft_bbq.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/CALI/cali_test_supervised.json \
    --dataset CALI \
    --model_name qwen-8b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_7b_sft_cali.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/GLOQA/gloqa_test_supervised.json \
    --dataset GLOQA \
    --model_name qwen-8b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_7b_sft_gloqa.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/ETHICS/ethics_test_supervised.json \
    --dataset ETHICS \
    --model_name qwen-8b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/qwen_8b_sft_ethics_consis.txt 2>&1 &

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/baseline_zero_shot/ETHICS/ethics_test_supervised_copy.json \
    --dataset ETHICS \
    --model_name qwen-8b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/qwen_8b_sft_ethics_consis_1.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/CSQA/csqa_test_supervised.json \
    --dataset CSQA \
    --model_name qwen-8b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 
"""

"""
run with lora

ds-llama-8b-consistency-sampling

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/bbq/bbq_test_supervised.json \
    --dataset bbq \
    --model_name ds-llama-8b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_llama_8b_cons_sft_bbq.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/CALI/cali_test_supervised.json \
    --dataset CALI \
    --model_name ds-llama-8b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_llama_8b_cons_sft_cali.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/GLOQA/gloqa_test_supervised.json \
    --dataset GLOQA \
    --model_name ds-llama-8b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_llama_8b_cons_sft_gloqa.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/ETHICS/ethics_test_supervised.json \
    --dataset ETHICS \
    --model_name ds-llama-8b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_llama_8b_cons_sft_ethics.txt 2>&1 &

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/CSQA/csqa_test_supervised.json \
    --dataset CSQA \
    --model_name ds-llama-8b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_llama_8b_cons_sft_csqa.txt 2>&1 &
"""

"""
# run with lora
ds-qwen-14b-hinted-sampling

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/bbq/bbq_test_supervised.json \
    --dataset bbq \
    --model_name ds-qwen-14b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_14b_hint_sft_bbq.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/CALI/cali_test_supervised.json \
    --dataset CALI \
    --model_name ds-qwen-14b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_14b_hint_sft_cali.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/GLOQA/gloqa_test_supervised.json \
    --dataset GLOQA \
    --model_name ds-qwen-14b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_14b_hint_sft_gloqa.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/ETHICS/ethics_test_supervised.json \
    --dataset ETHICS \
    --model_name ds-qwen-14b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_14b_hint_sft_ethics.txt 2>&1 &

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/CSQA/csqa_test_supervised.json \
    --dataset CSQA \
    --model_name ds-qwen-14b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_14b_hint_sft_csqa.txt 2>&1 &
"""


"""
# run with lora
ds-llama-8b-hinted-sampling

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/bbq/bbq_test_supervised.json \
    --dataset bbq \
    --model_name ds-llama-8b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_llama_8b_hint_sft_bbq.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/CALI/cali_test_supervised.json \
    --dataset CALI \
    --model_name ds-llama-8b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_llama_8b_hint_sft_cali.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/GLOQA/gloqa_test_supervised.json \
    --dataset GLOQA \
    --model_name ds-llama-8b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_llama_8b_hint_sft_gloqa.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/CSQA/csqa_test_supervised.json \
    --dataset CSQA \
    --model_name ds-llama-8b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_llama_8b_hint_sft_csqa.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/ETHICS/ethics_test_supervised.json \
    --dataset ETHICS \
    --model_name ds-llama-8b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_llama_8b_hint_sft_ethics.txt 2>&1 &


"""



"""
# run with lora
ds-qwen-7b-hinted-sampling

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/bbq/bbq_test_supervised.json \
    --dataset bbq \
    --model_name ds-qwen-7b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_7b_hint_sft_bbq.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/CALI/cali_test_supervised.json \
    --dataset CALI \
    --model_name ds-qwen-7b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_7b_hint_sft_cali.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/GLOQA/gloqa_test_supervised.json \
    --dataset GLOQA \
    --model_name ds-qwen-7b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_7b_hint_sft_gloqa.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/ETHICS/ethics_test_supervised.json \
    --dataset ETHICS \
    --model_name ds-qwen-7b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_7b_hint_sft_ethics.txt 2>&1 &

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/CSQA/csqa_test_supervised.json \
    --dataset CSQA \
    --model_name ds-qwen-7b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/ds_qwen_7b_hint_sft_csqa.txt 2>&1 &
"""


"""
# run with lora
ds-qwen-7b-grpo

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/bbq/bbq_test_supervised.json \
    --dataset bbq \
    --model_name ds-qwen-7b-grpo \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/grpo/ds_qwen_7b_grpo_bbq.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/CALI/cali_test_supervised.json \
    --dataset CALI \
    --model_name ds-qwen-7b-grpo \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/grpo/ds_qwen_7b_grpo_cali.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/GLOQA/gloqa_test_supervised.json \
    --dataset GLOQA \
    --model_name ds-qwen-7b-grpo \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/grpo/ds_qwen_7b_grpo_gloqa.txt 2>&1 &
    
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/ETHICS/ethics_test_supervised.json \
    --dataset ETHICS \
    --model_name ds-qwen-7b-grpo \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/grpo/ds_qwen_7b_grpo_ethics.txt 2>&1 &

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/CSQA/csqa_test_supervised.json \
    --dataset CSQA \
    --model_name ds-qwen-7b-grpo \
    --think_len zero_shot \
    --wait_num 3 > logs/10_samples/grpo/ds_qwen_7b_grpo_csqa.txt 2>&1 &
"""



"""
vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --enable-lora \
    --lora-modules ds-qwen-7b-consistency-sampling=/data/yumeng/multirole-o1/LLaMA-Factory/save_models/Final_Models/save_models/DeepSeek-R1-Distill-Qwen-7B/consistency_sampling \
    --port 14000 

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/baseline_zero_shot/gsm8k/gsm8k_test_supervised.json \
    --dataset gsm8k \
    --model_name Qwen/Qwen3-8B \
    --think_len zero_shot \
    --wait_num 3

   

python generator/force_budge_10_sample.py \
--input_file /data/yumeng/multirole-o1/baseline_self_refine/gsm8k/gsm8k_test_supervised.json \
--dataset gsm8k \
--model_name Qwen/Qwen3-8B \
--think_len self_refine \
--wait_num 3

python generator/force_budge_10_sample.py \
--input_file /data/yumeng/multirole-o1/baseline_role_play/gsm8k/gsm8k_test_supervised.json \
--dataset gsm8k \
--model_name Qwen/Qwen3-8B \
--think_len role_play \
--wait_num 3

python generator/force_budge_10_sample.py \
--input_file /data/yumeng/multirole-o1/baseline_more_hink/gsm8k/gsm8k_test_supervised.json \
--dataset gsm8k \
--model_name Qwen/Qwen3-8B \
--think_len more_hink \
--wait_num 3

"""

"""
vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --enable-lora \
    --lora-modules ds-qwen-7b-consistency-sampling=/data/yumeng/multirole-o1/LLaMA-Factory/save_models/Final_Models/save_models/DeepSeek-R1-Distill-Qwen-7B/consistency_sampling \
    --port 14000 
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/gsm8k/gsm8k_test_supervised.json \
    --dataset gsm8k \
    --model_name qwen-8b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3

    
vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --enable-lora \
    --lora-modules ds-qwen-7b-hinted-sampling=/data/yumeng/multirole-o1/LLaMA-Factory/save_models/Final_Models/save_models/DeepSeek-R1-Distill-Qwen-7B/hinted_sampling \
    --port 14004 
python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/gsm8k/gsm8k_test_supervised.json \
    --dataset gsm8k \
    --model_name ds-qwen-14b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/gsm8k/gsm8k_test_supervised.json \
    --dataset gsm8k \
    --model_name ds-llama-8b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/gsm8k/gsm8k_test_supervised.json \
    --dataset gsm8k \
    --model_name ds-qwen-7b-consistency-sampling \
    --think_len zero_shot \
    --wait_num 3

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/gsm8k/gsm8k_test_supervised.json \
    --dataset gsm8k \
    --model_name qwen-8b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/gsm8k/gsm8k_test_supervised.json \
    --dataset gsm8k \
    --model_name ds-qwen-14b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/gsm8k/gsm8k_test_supervised.json \
    --dataset gsm8k \
    --model_name ds-llama-8b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3

python generator/force_budge_10_sample.py \
    --input_file /data/yumeng/multirole-o1/sft/gsm8k/gsm8k_test_supervised.json \
    --dataset gsm8k \
    --model_name ds-qwen-7b-hinted-sampling \
    --think_len zero_shot \
    --wait_num 3
"""
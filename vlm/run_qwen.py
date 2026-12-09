"""Run items on a local Qwen2.5-VL or Qwen3-VL model (greedy decoding, 24 new tokens).

Usage: python vlm/run_qwen.py --items data/items/items-study.jsonl --model Qwen/Qwen2.5-VL-7B-Instruct \
           --out data/responses/qwen2.5-vl-7b.jsonl [--load-4bit] [--mem-fraction 0.72]

Same prompts and "Image k:" labels as the Gemini runner. Resumable. --load-4bit (used for Qwen2.5-VL-32B on a 24 GB
GPU): bitsandbytes NF4 weights with double quantisation and bf16 compute; the vision encoder and lm_head stay in bf16.
Qwen2.5-VL images go through qwen_vl_utils; Qwen3-VL images are passed as PIL images with the processor's defaults.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--items', required=True); ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--filter', default=''); ap.add_argument('--mem-fraction', type=float, default=0.72)
    ap.add_argument('--load-4bit', action='store_true')
    a = ap.parse_args()
    qwen3 = 'qwen3-vl' in a.model.lower()
    torch.cuda.set_per_process_memory_fraction(a.mem_fraction, 0)
    items = [json.loads(l) for l in open(a.items)]
    if a.filter:
        items = [x for x in items if a.filter in x['item_id']]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)['item_id'] for l in open(out)} if out.exists() else set()
    todo = [x for x in items if x['item_id'] not in done]
    if a.limit:
        todo = todo[:a.limit]
    kw = {}
    if a.load_4bit:
        kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                       bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                                       llm_int8_skip_modules=['visual', 'lm_head'])
    if qwen3:
        from transformers import Qwen3VLForConditionalGeneration as Model
    else:
        from qwen_vl_utils import process_vision_info
        from transformers import Qwen2_5_VLForConditionalGeneration as Model
    model = Model.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map={'': 0}, **kw)
    model.eval()
    proc = AutoProcessor.from_pretrained(a.model)
    with open(out, 'a') as f:
        for n, item in enumerate(todo):
            content = []
            for i, p in enumerate(item['images']):
                content += [{'type': 'text', 'text': f'Image {i + 1}:'},
                            {'type': 'image'} if qwen3 else {'type': 'image', 'image': f'file://{p}'}]
            content.append({'type': 'text', 'text': item['prompt']})
            msgs = [{'role': 'user', 'content': content}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            if qwen3:
                imgs = [Image.open(p).convert('RGB') for p in item['images']]
                inp = proc(text=[text], images=imgs, padding=True, return_tensors='pt').to('cuda:0')
            else:
                imgs, vids = process_vision_info(msgs)
                inp = proc(text=[text], images=imgs, videos=vids, padding=True, return_tensors='pt').to('cuda:0')
            with torch.inference_mode():
                gen = model.generate(**inp, max_new_tokens=24, do_sample=False)
            ans = proc.batch_decode(gen[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]
            f.write(json.dumps({'item_id': item['item_id'], 'model': a.model + ('|nf4' if a.load_4bit else ''), 'status': 'ok', 'text': ans,
                                'n_input_tokens': int(inp.input_ids.shape[1]),
                                'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}) + '\n'); f.flush()
            if (n + 1) % 100 == 0:
                print(n + 1, '/', len(todo), flush=True)
    print('DONE', len(todo), 'peak_gpu_gb', round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)


if __name__ == '__main__':
    main()

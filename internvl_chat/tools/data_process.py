def convert_VLMEvalKit_tsv_to_InternVL_jsonl():
    import json
    import os
    import csv
    from tqdm import tqdm
    import sys

    tsv_path = "/home/lin/LMUData/AI2D_TEST.tsv"
    jsonl_path = "/home/lin/datasets/InternVL-Chat-V1-2-SFT-Data/opensource/ai2d_test_3k.jsonl"    

    # increase csv field size limit to handle very large fields
    max_int = sys.maxsize
    while True:
        try:
            csv.field_size_limit(max_int)
            break
        except OverflowError:
            max_int = max_int // 10
        
    samples_count = 0
    with open(tsv_path, 'rt', encoding='utf-8') as tsv_file, open(jsonl_path, 'wt', encoding='utf-8') as jsonl_file:
        reader = csv.reader(tsv_file, delimiter='\t', quotechar='"')
        header = next(reader)  # skip header
        for items in tqdm(reader):
            if len(items) != len(header):
                continue
            index, question, A, B, C, D, answer, category, abcLabel, image_path, image = items

            image_path = image_path.replace('ai2d/', '')

            answer_map = {'A': A, 'B': B, 'C': C, 'D': D}
            answer_string = answer_map.get(answer, "")
            jsonl_obj = {
                'id': index,
                'image': image_path,
                "conversations": [
                    {"from": "human", "value": f"<image>\n{question}\n{A}\n{B}\n{C}\n{D}\nPlease answer the question based on the options mentioned before."},
                    {"from": "gpt", "value": answer_string}
                ]
            }
            jsonl_file.write(json.dumps(jsonl_obj, ensure_ascii=False) + '\n')
            samples_count += 1
    
    print(f'Converted {samples_count} samples from {tsv_path} to {jsonl_path}')

if __name__ == '__main__':
    convert_VLMEvalKit_tsv_to_InternVL_jsonl()
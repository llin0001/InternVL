from transformers import Trainer
import torch
import numpy as np

class InternVLTrainer(Trainer):
    import torch

    import torch

    def find_first_subsequence_position(self, seq, subseq):
        subseq = subseq.to(seq.device)

        seq_len = seq.size(0)
        sub_len = subseq.size(0)

        if sub_len > seq_len:
            return -1  # subsequence can't fit inside seq

        # Create a sliding window: shape [seq_len - sub_len + 1, sub_len]
        windows = seq.unfold(0, sub_len, 1)

        # Compare each window with the subsequence
        matches = (windows == subseq).all(dim=1)

        # Find first match
        match_positions = matches.nonzero(as_tuple=True)[0]
        return match_positions[0].item() if len(match_positions) > 0 else -1


    def build_generation_inputs(self, full_input_ids, full_attention_mask, tokenizer):
        """
        Create truncated input_ids and attention_mask for model.generate().

        Args:
            full_input_ids (torch.Tensor): [batch_size, seq_len]
                Full input sequence, includes user + assistant + gold answer.
            full_attention_mask (torch.Tensor): [batch_size, seq_len]
                Attention mask aligned with full_input_ids.
            tokenizer (PreTrainedTokenizer):
                Tokenizer with special token IDs.

        Returns:
            generation_input_ids (torch.Tensor): Truncated and padded input_ids for generation.
            generation_attention_mask (torch.Tensor): Matching attention mask for generation.
        """
        batch_size = full_input_ids.size(0)
        
        assistant_token_ids = tokenizer("<|im_start|>assistant\n", return_tensors='pt').input_ids[0]        

        truncated_input_ids = []
        truncated_attention_masks = []

        # Process each example individually
        for i in range(batch_size):
            seq = full_input_ids[i]
            mask = full_attention_mask[i]

            # 1. Find the first <|im_start|>assistant\n position
            assistant_positions = self.find_first_subsequence_position(seq, assistant_token_ids)            

            if assistant_positions == -1:
                # If no assistant token found, keep the entire sequence
                cutoff = len(seq)
            else:
                cutoff = assistant_positions + assistant_token_ids.size(0)

            # 3. Slice sequence up to cutoff
            truncated_seq = seq[:cutoff]
            truncated_mask = mask[:cutoff]

            truncated_input_ids.append(truncated_seq)
            truncated_attention_masks.append(truncated_mask)

        # 4. Pad batch to uniform length
        max_len = max(t.size(0) for t in truncated_input_ids)

        generation_input_ids = torch.full(
            (batch_size, max_len),
            fill_value=tokenizer.pad_token_id,
            dtype=torch.long,
            device=full_input_ids.device
        )

        generation_attention_mask = torch.zeros(
            (batch_size, max_len),
            dtype=torch.long,
            device=full_attention_mask.device
        )

        for i, (seq, mask) in enumerate(zip(truncated_input_ids, truncated_attention_masks)):
            seq_len = seq.size(0)
            generation_input_ids[i, -seq_len:] = seq
            generation_attention_mask[i, -seq_len:] = mask

        return generation_input_ids, generation_attention_mask

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """
        Custom prediction step for MLLM.
        - Generates text outputs using model.generate()
        - Computes loss if labels are provided
        """

        inputs = self._prepare_inputs(inputs)

        full_input_ids = inputs["input_ids"]
        full_attention_mask = inputs["attention_mask"]
        pixel_values = inputs.get("pixel_values")

        # === Step 1: Build truncated generation inputs ===
        generation_input_ids, generation_attention_mask = self.build_generation_inputs(
            full_input_ids=full_input_ids,
            full_attention_mask=full_attention_mask,
            tokenizer=self.tokenizer
        )

        # Debug check
        # print("Decoded truncated prompt[0]:\n",
        #     self.tokenizer.decode(generation_input_ids[0], skip_special_tokens=False))

        generation_config = {
            "do_sample": False,                 # Deterministic greedy decoding
            "max_new_tokens": 256,              # Adjust for Q&A
            "eos_token_id": self.tokenizer.eos_token_id,
            "top_p": 0.95,                       # Ignored since do_sample=False
            "temperature": 0.6                   # Ignored since do_sample=False
        }

        model.eval()

        # Decide which precision to use
        if self.args.bf16:
            autocast_dtype = torch.bfloat16
        elif self.args.fp16:
            autocast_dtype = torch.float16
        else:
            autocast_dtype = None

        with torch.no_grad():
            # Extract multimodal inputs
            pixel_values = inputs.get("pixel_values")      # Image tensor            
                         
            if autocast_dtype is not None:
                with torch.autocast("cuda", dtype=autocast_dtype):
                    self.tokenizer.padding_side = 'left'
                    generated_ids = model.generate(
                        input_ids=generation_input_ids,
                        attention_mask=generation_attention_mask,
                        pixel_values=pixel_values,
                        **generation_config
                    )
            else:
                print("Autocast not used")
                generated_ids = model.generate(
                    input_ids=generation_input_ids,
                    attention_mask=generation_attention_mask,
                    pixel_values=pixel_values,
                    **generation_config
                )

            # Decode generated ids to strings
            generated_texts = self.tokenizer.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )

            # 2. Compute loss only if labels exist
            loss = None
            if "labels" in inputs:
                if autocast_dtype is not None:
                    with torch.autocast("cuda", dtype=autocast_dtype):
                        outputs = model(
                            input_ids=full_input_ids,
                            attention_mask=full_attention_mask,
                            pixel_values=pixel_values,
                            image_flags=inputs.get("image_flags", None),
                            labels=inputs["labels"],
                        )
                else:
                    outputs = model(
                        input_ids=full_input_ids,
                        attention_mask=full_attention_mask,
                        pixel_values=pixel_values,
                        image_flags=inputs.get("image_flags", None),
                        labels=inputs["labels"],
                    )
                loss = outputs.loss

            return loss, generated_ids, inputs.get("labels", None)    

    pass
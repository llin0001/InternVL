1. tokenize input:
internvl_chat/internvl/train/dataset.py: preprocess_internvl2_5
*input_ids has place holder for multiple images from one sample. Just replace the place holder with images embeddings.

2. model: InternVLChatModel
internvl_chat/internvl/model/internvl_chat/modeling_internvl_chat.py
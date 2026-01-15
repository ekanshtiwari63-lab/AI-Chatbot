from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_name = "microsoft/DialoGPT-medium"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

print("🤖 Chatbot is ready! Type 'quit' to stop.\n")

chat_history_ids = None

while True:
    user_input = input("You: ")
    
    if user_input.lower() == "quit":
        print("Chatbot: Goodbye! 👋")
        break
    
    input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors='pt')
    
    if chat_history_ids is not None:
        bot_input_ids = torch.cat([chat_history_ids, input_ids], dim=-1)
    else:
        bot_input_ids = input_ids
    
    chat_history_ids = model.generate(
        bot_input_ids,
        max_length=1000,
        pad_token_id=tokenizer.eos_token_id
    )

    bot_reply = tokenizer.decode(
        chat_history_ids[:, bot_input_ids.shape[-1]:][0],
        skip_special_tokens=True
    )

    print(f"Chatbot: {bot_reply}")


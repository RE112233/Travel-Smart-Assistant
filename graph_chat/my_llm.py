from langchain_community.chat_models import  ChatTongyi
from env_utils import DASHSCOPE_API_KEY
llm = ChatTongyi(
    model="qwen3-max",  # 可选：qwen-turbo, qwen-plus, qwen-max
    api_key = DASHSCOPE_API_KEY,
)

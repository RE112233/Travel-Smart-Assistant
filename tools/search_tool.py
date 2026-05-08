import os
from typing import  Any,Type
from langchain.tools import  BaseTool
from langgraph.types import interrupt
from pydantic import  BaseModel,Field
from zai import ZhipuAiClient

# 加载 .env 文件中的环境变量
try:
    from dotenv import load_dotenv
    # 指定 .env 文件路径（相对于当前脚本）
    env_path = os.path.join(os.path.dirname(__file__), '.env')
    load_dotenv(dotenv_path=env_path)
except ImportError:
    print("警告: 未安装 python-dotenv 库")
    print("请运行: pip install python-dotenv")

zhipuai_client = ZhipuAiClient(api_key=os.getenv("ZHIPU_API_KEY"))


class SearchArgs(BaseModel):
    """Search arguments."""

    query: str = Field(..., description="需要进行网络搜索的信息")


class MySearchTool(BaseTool):
    """Search tool."""

    name:str = "search_tool"
    description: str = "用于进行网络搜索"
    return_direct:bool = False # 是否直接返回工具执行结果，而不经过 LLM 处理 False：搜索新闻、查询天气等需要 LLM 整理和自然语言化的信息
    args_schema: Type[BaseModel] = SearchArgs

    def _run(self, query: str) -> str:
        """Use the tool."""
        print("大模型正在尝试使用网络搜索工具...")
        response = interrupt(
            f"AI大模型尝试调用工具'search_tool'来完成数据搜索，"
            f"请审核并选择：批准（y）或直接给我工具执行的答案。"
        )# 字典类型，由人工输入的：批准（y）,工具执行的答案或者拒绝执行工具的理由。
        if response["answer"]== "y":
            pass
        else:
            return f"人工终止该工具的调用，给出的理由或者拒绝执行工具理由为：{response['answer']}"
        try:
            # 使用 ZhipuAiClient 进行网络搜索
            response = zhipuai_client.web_search.web_search(
                search_engine="search_std",
                search_query=query,
            )
            if response.search_result:
                return "\n\n".join([d.content for d in response.search_result])
            return "没有找到相关的信息"
        except Exception as e:
            print(e)
            return f"没有搜索到任何内容"


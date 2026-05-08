from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.types import interrupt


APPROVE_ANSWERS = {"y", "yes", "批准", "同意", "确认", "approve"}


class HumanInterruptTool(BaseTool):
    """Wrap a tool with a human approval interrupt before execution."""

    wrapped_tool: BaseTool

    def _run(self, *args: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        response = interrupt(
            {
                "tool": self.wrapped_tool.name,
                "args": kwargs,
                "message": (
                    f"AI 大模型尝试调用敏感工具 '{self.wrapped_tool.name}'，"
                    "该操作可能会修改预订或订单数据。请输入 y 批准执行，"
                    "或输入拒绝原因/替代答案。"
                ),
            }
        )
        answer = str(response.get("answer", "")).strip().lower()
        if answer not in APPROVE_ANSWERS:
            return f"人工终止敏感工具 '{self.wrapped_tool.name}' 的调用，原因或替代答案为：{response.get('answer', '')}"
        # 构建工具输入
        tool_input = kwargs if kwargs else args[0] if args else {}
        if config is None:
            return self.wrapped_tool.invoke(tool_input)
        return self.wrapped_tool.invoke(tool_input, config=config)

    async def _arun(self, *args: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        response = interrupt(
            {
                "tool": self.wrapped_tool.name,
                "args": kwargs,
                "message": (
                    f"AI 大模型尝试调用敏感工具 '{self.wrapped_tool.name}'，"
                    "该操作可能会修改预订或订单数据。请输入 y 批准执行，"
                    "或输入拒绝原因/替代答案。"
                ),
            }
        )
        answer = str(response.get("answer", "")).strip().lower()
        if answer not in APPROVE_ANSWERS:
            return f"人工终止敏感工具 '{self.wrapped_tool.name}' 的调用，原因或替代答案为：{response.get('answer', '')}"

        tool_input = kwargs if kwargs else args[0] if args else {}
        if config is None:
            return await self.wrapped_tool.ainvoke(tool_input)
        return await self.wrapped_tool.ainvoke(tool_input, config=config)


def with_human_interrupt(tool: BaseTool) -> BaseTool:
    """Return a tool that asks for human approval before invoking the original tool."""
    return HumanInterruptTool(
        name=tool.name,
        description=tool.description, #  # 工具描述（LLM理解工具用途）
        args_schema=tool.args_schema,   # 参数结构定义（Pydantic模型）
        return_direct=tool.return_direct,# 是否直接返回结果给用户
        wrapped_tool=tool,
    )

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import MessagesState

from tools.flights_tools import fetch_user_flight_information

def format_flight_info(flight_data: list[dict]) -> str:
    """
    将航班数据格式化为中文字符串
    假设返回的是单条航班信息
    """
    flight = flight_data[0]  # 假设输入列表非空，取第一条记录

    return (
        f"已查询到您的航班信息：\n"
        f"- 机票号：{flight['ticket_no']}\n"
        f"- 预订编号：{flight['book_ref']}\n"
        f"- 航班号：{flight['flight_no']} ({flight['flight_id']})\n"
        f"- 出发机场：{flight['departure_airport']}\n"
        f"- 到达机场：{flight['arrival_airport']}\n"
        f"- 计划起飞时间：{flight['scheduled_departure']}\n"
        f"- 计划到达时间：{flight['scheduled_arrival']}\n"
        f"- 座位号：{flight['seat_no']}\n"
        f"- 舱位条件：{flight['fare_conditions']}"
    )
#  LangGraph 中，节点通常是 Python 函数（同步或异步），其中第一个位置参数是状态，（可选地）第二个位置参数是“配置”，包含可选的可配置参数（例如 thread_id）。
def get_user_info(state:MessagesState,config:RunnableConfig):
    """
    获取用户的航班信息并更新状态字典
    参数：
        state(State)： 当前状态字典
    返回：
        dict: 包含用户新的的新状态字典
    """
    #return {}
    if 'messages' in state:
        for message in state['messages']:
            # 如果已经查了航班信息，则不重复查询
            if isinstance(message,AIMessage) and message.id == 'user_info_success':
                return
    flight_data = fetch_user_flight_information(config)
    if flight_data:
        flight_message = AIMessage(
            content=format_flight_info(flight_data),
            additional_kwargs={},
            id = 'user_info_success',
        ) # 将内容拼装为一个消息
    else:
        flight_message = AIMessage(
            content="未找到您的航班信息，请检查输入的旅客信息是否正确。",
            additional_kwargs={},
            id = 'user_info_fail',
        )
    return {
        "messages":[flight_message], # 新增AIMessage
            }
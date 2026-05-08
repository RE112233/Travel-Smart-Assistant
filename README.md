# 智能助手 Supervisor

基于 LangGraph 和 LangChain 构建的多智能体旅行服务助手。项目通过一个监督智能体统一理解用户请求，并按任务类型分派给网络搜索、航班、酒店、租车和旅行产品等专业子智能体；涉及订单修改、取消、预订等敏感操作时，会通过人工确认中断机制进行审批。

## 项目结构图

![Supervisor 结构图](graph_chat/graph_supervisor.png)

## 核心能力

- 自动获取当前乘客的航班信息，并写入对话上下文。
- 使用 Supervisor 智能体判断用户意图并分派任务。
- 支持航班查询、改签、取消。
- 支持酒店查询、预订、修改、取消。
- 支持租车查询、预订、修改、取消。
- 支持旅行产品查询、预订、修改、取消。
- 支持网络搜索工具，并在调用前请求人工批准。
- 对会修改数据库的敏感工具统一添加人工确认。

## 目录说明

```text
.
├── graph_chat/
│   ├── graph.py                  # LangGraph 主流程入口
│   ├── all_agent.py              # Supervisor 与各子智能体定义
│   ├── fetch_user_info_node.py   # 初始化用户航班信息节点
│   ├── my_llm.py                 # 通义千问 ChatTongyi 模型配置
│   ├── env_utils.py              # 环境变量读取
│   ├── draw_png.py               # 结构图导出工具
│   └── graph_supervisor.png      # Supervisor 工作流结构图
├── tools/
│   ├── flights_tools.py          # 航班查询、改签、取消工具
│   ├── hotels_tools.py           # 酒店查询、预订、修改、取消工具
│   ├── car_tools.py              # 租车查询、预订、修改、取消工具
│   ├── trip_tools.py             # 旅行产品查询、预订、修改、取消工具
│   ├── search_tool.py            # 智谱网络搜索工具
│   ├── human_interrupt.py        # 敏感工具人工审批包装器
│   └── init_db.py                # 测试数据库重置与日期刷新
├── order_faq.md                  # 订单 FAQ 知识文件
├── travel2.sqlite                # 备份数据库
└── travel_new.sqlite             # 运行时测试数据库
```

## 工作流说明

1. 用户输入问题。
2. `fetch_user_info` 节点根据 `passenger_id` 查询乘客航班信息。
3. `supervisor` 智能体判断任务类型。
4. Supervisor 通过 handoff 工具将任务转交给对应子智能体。
5. 子智能体调用数据库工具或搜索工具完成任务。
6. 如涉及预订、取消、改签、订单修改等敏感操作，系统先中断并等待人工输入 `y` 批准。
7. 工具结果返回给智能体，由智能体生成最终回复。

## 环境要求

- Python 3.11 或更高版本
- 可用的 DashScope API Key
- 如需网络搜索，需要可用的智谱 API Key
- 本地 SQLite 数据库文件 `travel_new.sqlite` 和 `travel2.sqlite`

代码中使用到的主要依赖包括：

```bash
pip install langchain langchain-community langchain-core langgraph langgraph-runtime-inmem python-dotenv pandas pytz pydantic zai
```

## 环境变量

在项目根目录创建 `.env` 文件，并配置：

```env
DASHSCOPE_API_KEY=你的 DashScope API Key
ZHIPU_API_KEY=你的智谱 API Key
BASE_URL=
```

说明：

- `DASHSCOPE_API_KEY` 用于 `ChatTongyi` 调用 `qwen3-max`。
- `ZHIPU_API_KEY` 用于网络搜索工具。
- `REDIS_URI` 未配置时，代码会默认设置为 `redis://localhost:6379/0`。

## 运行方式

在项目根目录执行：

```bash
python graph_chat/graph.py
```

启动后在命令行输入问题，例如：

```text
用户：帮我查询一下我的航班信息
用户：帮我找一下巴塞尔附近的酒店
用户：我想取消我的酒店订单
```

程序每次启动会调用 `update_dates()`，用 `travel2.sqlite` 覆盖 `travel_new.sqlite`，并将示例数据中的时间更新到当前时间附近，便于测试航班改签等时间敏感逻辑。

## 智能体分工

| 智能体 | 职责 |
| --- | --- |
| `supervisor` | 统一调度，根据用户意图分派任务 |
| `research_agent` | 处理网络搜索和外部信息查询 |
| `flight_booking_agent` | 处理航班查询、改签、取消 |
| `book_hotel_agent` | 处理酒店查询、预订、修改、取消 |
| `car_rental_booking_agent` | 处理租车查询、预订、修改、取消 |
| `excursion_booking_agent` | 处理旅行推荐、旅行产品预订和修改 |

## 人工审批机制

项目通过 `tools/human_interrupt.py` 中的 `with_human_interrupt()` 包装敏感工具。被包装的工具在执行前会暂停工作流，并提示人工输入：

- 输入 `y`、`yes`、`批准`、`同意`、`确认` 或 `approve` 表示允许执行。
- 输入其他内容会终止该工具调用，并把输入内容作为拒绝原因或替代答案返回。

网络搜索工具 `MySearchTool` 也会在实际搜索前触发人工确认。

## 数据库说明

- `travel2.sqlite`：备份数据库，用于重置测试数据。
- `travel_new.sqlite`：运行时数据库，工具查询和修改的目标库。
- `tools/init_db.py`：负责在测试启动时刷新 `travel_new.sqlite`。

注意：运行主流程会覆盖 `travel_new.sqlite`，请勿将重要数据只保存在该文件中。

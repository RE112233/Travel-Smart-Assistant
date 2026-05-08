from langchain_core.messages import convert_to_messages


def pretty_print_message(message, indent=False):
    """
    格式化并打印消息（支持缩进）
    :param message: 输入字符串（通常为 HTML 或带换行的文本）
    :param indent: 是否启用缩进（每行前加制表符）
    """
    pretty_message = message.pretty_repr(html=True)

    if not indent:
        print(pretty_message)
        return
    indented_lines = ["\t" + line for line in pretty_message.split("\n")]
    indented = "\n".join(indented_lines)
    print(indented)


def pretty_print_messages(update, last_message=False):
    """
    格式化并打印更新中的消息（支持子图缩进）

    :param update: 更新对象（预期为 dict 或类似结构，含 'messages' 字段）
    :param last_message: 是否仅处理最后一条消息（True 时截取 messages[-1:]）
    """
    is_subgraph = False

    # 若 update 是元组（如 (ns, update)），解包；否则直接使用
    if isinstance(update, tuple):
        ns, update = update
        # 跳过父图更新（根据注释意图）
        if len(ns) == 0:
            return

        graph_id = ns[-1].split(":")[0]
        print(f"Update from subgraph {graph_id}:")
        print("\n")
        is_subgraph = True

    # 遍历 update 中的节点更新
    for node_name, node_update in update.items(): #  update.items() 的作用 它会返回字典中所有的 (键, 值) 对。
        update_label = f"Update from node {node_name}:"
        if is_subgraph:
            update_label = "\t" + update_label
        print(update_label)
        print("\n")

        if node_update:
            if isinstance(node_update, dict) and 'messages' in node_update:
                messages = convert_to_messages(node_update['messages'])
            elif isinstance(node_update, list):
                messages = convert_to_messages(node_update)
            else:
                messages = []

            if last_message:
                messages = messages[-1:]

            for m in messages:
                pretty_print_message(m, indent=is_subgraph)
            print("\n")


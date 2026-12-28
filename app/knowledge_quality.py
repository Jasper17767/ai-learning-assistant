import re
from .source_content import knowledge_source


QUALITY_VERSION = 7
REFERENCE = "https://d2l.ai/"
VOCABULARY = {
    "tensor": ("张量", ("张量", "tensor", "tensors")),
    "data_split": ("数据划分", ("数据划分", "数据集划分", "训练验证测试划分", "训练/验证/测试划分", "data splitting")),
    "data_leakage": ("数据泄漏", ("数据泄漏", "数据泄漏的防范", "data leakage")),
    "preprocessing": ("数据预处理", ("数据预处理", "input preprocessing", "data preprocessing")),
    "learning_rate": ("学习率", ("学习率", "learning rate")),
    "hyperparameters": ("超参数", ("超参数", "hyperparameters", "hyperparameter")),
    "forward": ("前向传播", ("前向传播", "forward propagation", "forward pass")),
    "loss": ("损失函数", ("损失函数", "loss function", "loss functions")),
    "cross_entropy": ("交叉熵损失", ("交叉熵", "cross-entropy", "cross entropy", "crossentropyloss")),
    "gradient": ("梯度", ("梯度", "gradient", "gradients")),
    "backprop": ("反向传播", ("反向传播", "backpropagation", "backward propagation")),
    "graph": ("计算图", ("计算图", "computation graph", "computational graph")),
    "optimizer": ("梯度下降", ("梯度下降", "gradient descent")),
    "sgd": ("随机梯度下降", ("随机梯度下降", "stochastic gradient descent", "sgd")),
    "optimizer_family": ("优化器", ("优化器", "optimizer", "optimizers")),
    "convolution": ("卷积层", ("卷积层", "卷积运算", "convolutional layer", "convolution layer", "convolutions")),
    "pooling": ("池化层", ("池化层", "pooling", "pooling layer")),
    "max_pooling": ("最大池化", ("最大池化", "max pooling", "maxpooling")),
    "relu": ("ReLU", ("relu", "relu 激活", "relu激活", "rectified linear unit")),
    "cnn": ("卷积神经网络", ("卷积神经网络", "cnn", "convolutional neural network", "convolutional neural networks")),
    "dropout": ("Dropout", ("dropout", "dropout 正则化", "dropout正则化", "dropout regularization", "随机失活", "暂退法")),
    "overfit": ("过拟合", ("过拟合", "overfitting")),
    "generalization": ("泛化能力", ("泛化能力", "泛化", "generalization")),
    "accuracy": ("分类准确率", ("测试准确率", "分类准确率", "accuracy")),
}
DEPENDENCIES = {
    ("tensor", "forward"), ("tensor", "convolution"), ("tensor", "pooling"),
    ("forward", "loss"), ("loss", "cross_entropy"), ("loss", "backprop"),
    ("gradient", "backprop"), ("graph", "backprop"), ("gradient", "optimizer"),
    ("optimizer", "sgd"),
    ("data_split", "generalization"),
    ("overfit", "dropout"),
}
PARTS = {("convolution", "cnn"), ("pooling", "cnn")}
SPECIALIZATIONS = {("cross_entropy", "loss"), ("sgd", "optimizer"), ("max_pooling", "pooling"),
                   ("learning_rate", "hyperparameters")}
FOUNDATIONS = {"backprop": ("loss", "gradient", "graph"), "optimizer": ("gradient",), "dropout": ("overfit",)}


def signature(value):
    value = re.sub(r"\s+", " ", value).strip().casefold()
    return re.sub(r"(?:的)?(?:定义|原理介绍|基本概念|概念介绍|基础介绍)$", "", value).strip()


def vocabulary_key(label):
    name = signature(label)
    candidates = {name, *(signature(part) for part in re.split(r"[()（）]", name) if part.strip())}
    return next((key for key, (canonical, aliases) in VOCABULARY.items()
                 if signature(canonical) in candidates or candidates.intersection(aliases)), None)


def mentioned(alias, text):
    return bool(re.search(r"(?<![a-z])" + re.escape(alias) + r"(?![a-z])", text, re.I)) if alias.isascii() else alias in text


def grounded_definition(text, aliases):
    """Recover an actual defining clause, never the beginning of an arbitrary chunk."""
    sentences = re.split(r"(?<=[。！？;；])|(?<=[.!?])\s+|\n+", text)
    clauses = [clause for sentence in sentences for clause in [sentence, *sentence.split("，")]]
    for clause in clauses:
        clause = re.sub(r"\[[^\]]+\]", "", clause).strip(" #•-\t\r\n")
        if not clause or len(clause) > 260:
            continue
        for alias in aliases:
            pattern = r"(?<![a-z])" + re.escape(alias) + r"(?![a-z])" if alias.isascii() else re.escape(alias)
            for match in re.finditer(pattern, clause, re.I):
                if re.search(r"学习|掌握|了解|解释|介绍|后续|先备|先修|目标|需要|请", clause[:match.start()]):
                    continue
                # A mention inside a comparison or a whole/part sentence does
                # not define the mentioned object (e.g. CNN contains pooling).
                prefix = clause[:match.start()].strip(" *•-:：0123456789.、()（）")
                if prefix:
                    continue
                after = clause[match.end():]
                colon = re.match(r"\s*(?:[（(][^()（）]{0,70}[)）])?\s*[:：]\s*(.+)", after)
                if colon and match.start() <= 2 and len(colon[1]) >= 5 and not re.match(r"请|学习|了解|待补|见第", colon[1]) and not re.match(r"相对于[^，。]+$", colon[1]):
                    return clause
                if re.match(r"\s*(?:[（(][^()（）]{0,70}[)）])?\s*[:：]?\s*(?:是|为(?!了)|指|表示|描述|记录|衡量|刻画|计算|用于|组成|包含|含|根据|利用|通过|随机|更新|沿|在|把|将|用|defines?\b|computes?\b|measures?\b|is\b)", after, re.I):
                    return clause
    return None


def definition_ledger(sources):
    return {key: [(source, definition) for source in sources if knowledge_source(source)
                  if (definition := grounded_definition(source["text"], aliases))]
            for key, (_, aliases) in VOCABULARY.items()}


def refine_knowledge(output, sources):
    by_source = {source["id"]: source for source in sources}
    concepts, redirects, seen, changes, gaps, issues = [], {}, {}, [], [], []
    if len({concept.id for concept in output.concepts}) != len(output.concepts):
        raise ValueError("原始概念 id 重复")
    for concept in output.concepts:
        if not set(concept.sources) <= by_source.keys():
            raise ValueError("概念引用不存在的原文片段")
        if concept.kind in {"task", "implementation"} or re.match(
                r"^(?:实验任务|任务\s*\d|步骤\s*\d|编写|安装|运行|禁用|调用|清零|实现.*\.py|定义.*类)", concept.label) or re.search(
                r"[a-zA-Z_]\w*\.\w+|requires_grad|grad_fn|\w+\(\)|(?:训练|测试|优化).*循环|实现$|梯度清零|^参数更新(?:步骤)?$|^求梯度与参数更新$|形状表|^集合使用顺序$|(?:的)?(?:区别|区分)$|反向传播调用|梯度.*属性", concept.label) or re.search(
                r"requires_grad|grad_fn|optimizer_step|loss_backward", concept.id.replace("-", "_")):
            changes.append("移出知识层：" + concept.label)
            continue
        if re.search(r"与|及|和", concept.label) and not vocabulary_key(concept.label) and any(
                mentioned(alias, concept.label) for _, aliases in VOCABULARY.values() for alias in aliases):
            changes.append("拆除组合主题，单独回收有原文定义的概念：" + concept.label)
            continue
        key = vocabulary_key(concept.label)
        label = VOCABULARY[key][0] if key else re.sub(
            r"(?:的)?(?:定义|原理介绍|基本概念|概念介绍|基础介绍)$", "", concept.label).strip()
        identity = key or label
        if identity in seen:
            original = seen[identity]
            original.sources = sorted(set(original.sources + concept.sources))[:6]
            original.aliases = list(dict.fromkeys(original.aliases + [concept.label] + concept.aliases))[:5]
            redirects[concept.id] = original.id
            changes.append("合并同义概念：" + concept.label)
        else:
            node = concept.model_copy(deep=True, update={"label": label,
                "kind": "overview" if key == "cnn" or label in {"优化器", "超参数"} else concept.kind})
            node.aliases = list(dict.fromkeys(concept.aliases +
                ([concept.label] if concept.label != label else []) + (list(VOCABULARY[key][1]) if key else [])))[:5]
            seen[identity] = node
            concepts.append(node)
            redirects[concept.id] = node.id
    neural = any(key in seen for key in ("cnn", "convolution", "backprop", "optimizer"))
    ledger = definition_ledger(sources)
    if neural:
        for key, (label, aliases) in VOCABULARY.items():
            matches = ledger[key]
            if key not in seen and matches:
                from .course_material import Concept
                identifier = "grounded_" + key
                while identifier in redirects:
                    identifier += "_"
                node = Concept(id=identifier, label=label, summary=matches[0][1],
                    aliases=list(aliases)[:5], sources=[source["id"] for source, _ in matches[:6]],
                    kind="overview" if key == "cnn" else "concept")
                concepts.append(node)
                seen[key] = node
                redirects[node.id] = node.id
                changes.append("补回原文已出现的概念：" + label)
    # Canonical aliases may belong to only that concept, never to its general type.
    alias_owners = {}
    for node in concepts:
        own_key = vocabulary_key(node.label)
        cleaned = []
        for alias in node.aliases:
            other = vocabulary_key(alias)
            if other and own_key != other:
                changes.append("移除跨概念错误别名：" + node.label + " / " + alias)
                continue
            identity = signature(alias)
            if identity in alias_owners and alias_owners[identity] != node.id:
                issues.append({"type": "alias_conflict", "alias": alias, "concept": node.label})
                continue
            alias_owners[identity] = node.id
            cleaned.append(alias)
        node.aliases = list(dict.fromkeys(cleaned))[:5]
        # Prefer actual definitions over learning targets and implementation mentions.
        if own_key and ledger[own_key]:
            node.sources = [source["id"] for source, _ in ledger[own_key]][:6]
    if not concepts:
        raise ValueError("没有可验证的知识概念，任务和实现步骤不能代替知识点")
    if len(concepts) > 64:
        raise ValueError("概念超过单批容量，请拆分课程资料")
    keys = {node.id: vocabulary_key(node.label) for node in concepts}
    relations, edge_keys = [], set()
    def append(source, target, kind, reason, citations):
        identity = source, target, kind
        if source != target and identity not in edge_keys:
            from .course_material import Relation
            relations.append(Relation(source=source, target=target, type=kind, reason=reason, sources=citations[:6]))
            edge_keys.add(identity)
    for relation in output.relations:
        if relation.source not in redirects or relation.target not in redirects:
            changes.append("移除悬空或任务关系")
            continue
        source, target = redirects[relation.source], redirects[relation.target]
        pair = keys[source], keys[target]
        if relation.type == "contains" and (pair in PARTS or pair[::-1] in PARTS):
            changes.append("规范已知整体与组成方向")
            continue
        if relation.type in {"contains", "is_a"} and (pair in SPECIALIZATIONS or pair[::-1] in SPECIALIZATIONS):
            changes.append("规范特化关系为 is_a，组成与特化不混用")
            continue
        if pair in PARTS and relation.type == "prerequisite":
            continue
        if pair in SPECIALIZATIONS and relation.type == "prerequisite":
            changes.append("将特化关系从先修候选中移除：" + str(pair))
            continue
        if relation.type == "contains" and "forward" in pair:
            append(source, target, "related", "执行流程关联，不作为知识组成或强制先修；" + relation.reason, relation.sources)
            changes.append("将前向流程中的执行环节改为相关关系")
            continue
        if relation.type == "contains" and re.search(r"输出|产生|映射|生成", relation.reason):
            append(source, target, "related", "输出关联，不作为组成；" + relation.reason, relation.sources)
            changes.append("将产出关系从组成改为相关")
            continue
        if relation.type == "contains":
            # For unknown pairs, a reason explicitly saying A is part of B must agree with B contains A.
            left = next(n for n in concepts if n.id == source)
            right = next(n for n in concepts if n.id == target)
            if re.search(re.escape(left.label) + r".{0,6}(?:是|属于).{0,6}" + re.escape(right.label), relation.reason):
                issues.append({"type":"composition_direction", "from":left.label,"to":right.label,"reason":relation.reason})
                continue
        if relation.type == "prerequisite":
            if re.search(r"(?:digits|mnist|fashion).*(?:数据集)|load_digits", next(n.label for n in concepts if n.id == source), re.I):
                append(source, target, "related", "项目实例条件关联，不作为一般概念先修；" + relation.reason, relation.sources)
                changes.append("具体数据实例不作为一般知识的强先修")
                continue
            if all(pair) and pair not in DEPENDENCIES:
                changes.append("移除未经课程本体支持的先修关系：" + str(pair))
                continue
            if re.search(r"执行顺序|顺序上|位于.{0,12}之前|结构上相邻|流程顺序", relation.reason):
                append(source, target, "related", "实现顺序仅作关联；" + relation.reason, relation.sources)
                changes.append("执行顺序不作为强先修")
                continue
            if not all(pair) and (not relation.reason.strip() or not relation.sources
                    or not set(relation.sources) <= by_source.keys()):
                changes.append("移除没有解释和出处的先修关系")
                continue
        append(source, target, relation.type, relation.reason, relation.sources)
    for source, target in sorted(DEPENDENCIES | PARTS | SPECIALIZATIONS):
        if source in seen and target in seen:
            before, after = seen[source], seen[target]
            part = (source, target) in PARTS
            specialization = (source, target) in SPECIALIZATIONS
            append(after.id if part else before.id, before.id if part else after.id,
                   "contains" if part else "is_a" if specialization else "prerequisite",
                   "课程本体：组成关系，不代表先修" if part else
                   "课程本体：具体形式属于一般概念，不代表学习前置" if specialization else
                   "课程本体：理解后者所需的基础概念；" + REFERENCE,
                   sorted(set(before.sources + after.sources)))
    if "overfit" in seen and "generalization" in seen:
        append(seen["overfit"].id, seen["generalization"].id, "related",
               "教学关联：过拟合用于讨论泛化，不是理解泛化概念的强制先修",
               sorted(set(seen["overfit"].sources + seen["generalization"].sources)))
    for dependent, required in FOUNDATIONS.items():
        if dependent in seen:
            gaps.extend({"concept": VOCABULARY[key][0], "required_by": seen[dependent].label,
                         "status": "missing_from_material", "action": "补充基础课程资料后重新构建，不编造来源"}
                        for key in required if key not in seen)
    training_context = any(re.search(r"训练|training|train loop|optimization", source["text"], re.I) for source in sources)
    if "cnn" in seen and training_context:
        gaps.extend({"concept": VOCABULARY[key][0], "required_by": "卷积网络训练",
                     "status": "missing_from_material", "action": "补充基础课程资料后重新构建，不编造来源"}
                    for key in ("loss", "backprop") if key not in seen)
    from .course_material import prerequisite_order
    adjacency = {node.id: set() for node in concepts}
    for edge in relations:
        if edge.type == "prerequisite":
            adjacency[edge.source].add(edge.target)
    def reachable(start, target):
        pending, visited = [start], set()
        while pending:
            current = pending.pop()
            if current == target:
                return True
            if current not in visited:
                visited.add(current)
                pending.extend(adjacency[current] - visited)
        return False
    confirmed = []
    for edge in relations:
        if (edge.type == "prerequisite" and (keys[edge.source], keys[edge.target]) not in DEPENDENCIES
                and reachable(edge.target, edge.source)):
            changes.append("排除环路中未经课程本体确认的模型先修边：" + edge.source + " → " + edge.target)
        else:
            confirmed.append(edge)
    relations = confirmed
    prerequisite_order([node.id for node in concepts], [
        {"from": edge.source, "to": edge.target, "type": edge.type} for edge in relations])
    prerequisite_order([node.id for node in concepts], [
        {"from": edge.source, "to": edge.target, "type": "prerequisite"}
        for edge in relations if edge.type == "contains"])
    prerequisite_order([node.id for node in concepts], [
        {"from": edge.source, "to": edge.target, "type": "prerequisite"}
        for edge in relations if edge.type == "is_a"])
    return output.model_copy(update={"concepts": concepts, "relations": relations}), {
        "version": QUALITY_VERSION, "status": "needs_material" if gaps else "needs_review" if issues else "validated",
        "corrections": list(dict.fromkeys(changes)), "gaps": gaps,
        "structure_status": "passed", "coverage_status": "incomplete" if gaps else "passed",
        "semantic_review_status": "needs_review" if issues else "rule_checked",
        "unresolved_issues": issues,
        "definition_ledger": [{"concept":VOCABULARY[key][0],"sources":[s["id"] for s,_ in matches],
                               "extracted":key in seen} for key,matches in ledger.items() if matches],
        "scope": "当前全文资料的定义与规则检查；不等同独立专家语义验收", "reference": REFERENCE,
    }

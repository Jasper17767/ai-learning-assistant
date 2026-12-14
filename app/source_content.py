"""Content roles shared by material extraction and reading blocks; source IDs never change."""
import re


def section_name(title):
    title = re.sub(r"\s*·\s*表\s*\d+.*$", "", title).strip(" #*\t")
    title = re.sub(r"^第\s*[\d一二三四五六七八九十百]+\s*[章节]\s*", "", title)
    return re.sub(r"^(?:[一二三四五六七八九十百]+[、.．]|\d+(?:\.\d+)*[.、．]?\s*)", "", title).strip()


def source_role(title):
    title = section_name(title).casefold()
    if re.match(r"参考(?:资料|文献)|来源索引|资料身份|版权|致谢|目录|封面|前言|延伸阅读|references|bibliography", title):
        return "reference"
    if re.match(r"(?:完成.*你应该能够|学习目标|教学目标|课程目标|前置|先备|先修|开始之前|适合人群|附录|learning objectives|prerequisites)", title):
        return "metadata"
    if re.match(r"(?:评价标准|作品与理解|评分|验收标准|考核|评价量规)", title):
        return "assessment"
    if re.match(r"(?:驱动问题|你要解决|项目任务|阶段[一二三四五六七八九十\d]|分阶段|展示与反思)", title):
        return "activity"
    return "knowledge"


def heading_only(source):
    text = source.get("text", source.get("snippet", "")).strip().lstrip("# ")
    return text == source.get("section", "").strip() or not text


def knowledge_source(source):
    return source_role(source.get("section", "")) == "knowledge" and not heading_only(source)

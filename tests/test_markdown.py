from rag.ingest.k8s_docs import doc_id_for, docs_url
from rag.ingest.markdown import clean_hugo, pack, slugify, split_front_matter, split_sections


def test_front_matter_parsed_and_removed():
    meta, body = split_front_matter("---\ntitle: Pods\nweight: 10\n---\n\nBody text\n")
    assert meta == {"title": "Pods", "weight": 10}
    assert body.strip() == "Body text"


def test_missing_or_broken_front_matter():
    assert split_front_matter("No front matter") == ({}, "No front matter")
    meta, _ = split_front_matter("---\ntitle: [unclosed\n---\nx")
    assert meta == {}


def test_shortcodes_rendered_to_text():
    text = clean_hugo(
        '<!-- overview -->A {{< glossary_tooltip text="Pod" term_id="pod" >}} runs.\n\n'
        '{{< feature-state for_k8s_version="v1.29" state="stable" >}}\n\n'
        "{{< note >}}\nCareful.\n{{< /note >}}\n\n"
        '## {{% heading "prerequisites" %}}\n\n'
        '{{< codenew file="pods/simple-pod.yaml" >}}'
    )
    assert "A Pod runs." in text
    assert "(Feature state: Kubernetes v1.29 [stable])" in text
    assert "**Note:** \nCareful." in text
    assert "## Before you begin" in text
    assert "(Example file: pods/simple-pod.yaml)" in text
    assert "{{" not in text and "<!--" not in text


def test_glossary_tooltip_without_text_falls_back_to_term():
    assert clean_hugo('{{< glossary_tooltip term_id="kubelet" >}}') == "kubelet"


def test_sections_follow_heading_path_and_ignore_code_fences():
    body = (
        "Intro.\n\n## Phase\n\nA.\n\n### Restart\n\nB.\n\n"
        "```yaml\n## not a heading\nx: 1\n```\n\n## Gates\n\nC.\n"
    )
    sections = split_sections(body)
    assert [s.path for s in sections] == [[], ["Phase"], ["Phase", "Restart"], ["Gates"]]
    assert "## not a heading" in sections[2].text
    assert sections[2].anchor == "restart"


def test_pack_respects_limit_and_keeps_code_blocks_whole():
    code = "```\n" + "\n".join(f"line {i}" for i in range(5)) + "\n```"
    text = "\n\n".join(["para one " * 10, code, "para two " * 10])
    pieces = pack(text, max_chars=120)
    assert all(len(p) <= 120 for p in pieces)
    assert any(code in p for p in pieces)


def test_pack_hard_splits_oversized_block():
    pieces = pack("\n".join("x" * 50 for _ in range(10)), max_chars=120)
    assert len(pieces) > 1
    assert all(len(p) <= 120 for p in pieces)


def test_slugify_matches_hugo_style():
    assert slugify("Define a `TCP` liveness probe!") == "define-a-tcp-liveness-probe"


def test_doc_ids_and_urls():
    assert doc_id_for("concepts/workloads/pods/_index.md") == "concepts/workloads/pods"
    assert doc_id_for("_index.md") == "index"
    assert doc_id_for("tasks/run.md") == "tasks/run"
    assert docs_url("1.36", "tasks/run") == "https://v1-36.docs.kubernetes.io/docs/tasks/run/"


def test_release_number_shortcodes_use_the_docs_version():
    text = clean_hugo(
        "apply v{{< skew currentVersion >}}.x, previous {{< skew currentVersionAddMinor -1 >}}, "
        'next {{< skew nextMinorVersion >}}, binary {{< param "version" >}}{{< version-check >}}',
        version="1.36",
    )
    assert text == "apply v1.36.x, previous 1.35, next 1.37, binary v1.36"
    assert clean_hugo("v{{< skew currentVersion >}}") == "v"  # unknown version: dropped

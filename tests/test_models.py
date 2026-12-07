"""
test_models.py

验证专利业务表的约束真的生效：去重靠数据库的唯一约束，而不是应用代码里「先查再插」。
跑在测试用的 SQLite 上；外键的 ON DELETE 行为 SQLite 默认不执行，留到真实 PG 上验证。
"""

import pytest
from sqlalchemy.exc import IntegrityError

from conversation import Conversation
from database import SessionLocal
from models import Document, OACitation, OAFinding, OfficeAction


@pytest.fixture
def session():
    s = SessionLocal()
    yield s
    s.rollback()
    for model in (OAFinding, OACitation, OfficeAction, Document, Conversation):
        s.query(model).delete()
    s.commit()
    s.close()


def _doc(**overrides):
    fields = {"doc_type": "patent", "content_sha256": "a" * 64}
    fields.update(overrides)
    return Document(**fields)


def test_document_defaults_to_pending(session):
    doc = _doc()
    session.add(doc)
    session.commit()
    assert doc.status == "pending"
    assert doc.created_at is not None


def test_same_content_hash_rejected(session):
    """D19：字节完全相同的文件不能入库两次"""
    session.add(_doc(content_sha256="b" * 64))
    session.commit()
    session.add(_doc(content_sha256="b" * 64))
    with pytest.raises(IntegrityError):
        session.commit()


def test_same_publication_number_rejected(session):
    session.add(_doc(content_sha256="c" * 64, publication_number="CN112345678A"))
    session.commit()
    session.add(_doc(content_sha256="d" * 64, publication_number="CN112345678A"))
    with pytest.raises(IntegrityError):
        session.commit()


def test_a_and_b_publications_are_different_documents(session):
    """同一件申请的 A（申请公布）和 B（授权公告）是两份文档"""
    session.add(_doc(content_sha256="e" * 64, publication_number="CN112345678A", kind_code="A"))
    session.add(_doc(content_sha256="f" * 64, publication_number="CN112345678B", kind_code="B"))
    session.commit()


def test_office_actions_without_publication_number_do_not_conflict(session):
    """审查意见没有公开号：唯一约束不比较 NULL，多条可以共存"""
    session.add(_doc(doc_type="office_action", content_sha256="1" * 64))
    session.add(_doc(doc_type="office_action", content_sha256="2" * 64))
    session.commit()


@pytest.mark.parametrize("field,value", [("doc_type", "random"), ("status", "running")])
def test_document_check_constraints(session, field, value):
    session.add(_doc(content_sha256="3" * 64, **{field: value}))
    with pytest.raises(IntegrityError):
        session.commit()


def test_conversation_status_check_constraint(session):
    session.add(Conversation(session_id="s", role="user", content="q", status="weird"))
    with pytest.raises(IntegrityError):
        session.commit()


def test_office_action_with_citation_and_finding(session):
    """B 场景的标准答案能完整存取：认定条目 → 对比文件 → 段落号"""
    oa_file = _doc(doc_type="office_action", content_sha256="4" * 64)
    ref = _doc(content_sha256="5" * 64, publication_number="CN109999999A")
    session.add_all([oa_file, ref])
    session.flush()

    oa = OfficeAction(document_id=oa_file.id, application_number="202110000000.0")
    session.add(oa)
    session.flush()

    cite = OACitation(
        office_action_id=oa.id,
        ref_label="对比文件1",
        ref_publication_number="CN109999999A",
        ref_document_id=ref.id,
    )
    session.add(cite)
    session.flush()

    session.add(
        OAFinding(
            office_action_id=oa.id,
            claim_no=1,
            feature_text="正极材料包括磷酸铁锂",
            citation_id=cite.id,
            cited_paragraphs=[35, 36, 37],
        )
    )
    session.commit()

    finding = session.query(OAFinding).one()
    assert finding.cited_paragraphs == [35, 36, 37]
    assert session.get(OACitation, finding.citation_id).ref_publication_number == "CN109999999A"


def test_duplicate_citation_label_in_same_office_action_rejected(session):
    oa_file = _doc(doc_type="office_action", content_sha256="6" * 64)
    session.add(oa_file)
    session.flush()
    oa = OfficeAction(document_id=oa_file.id, application_number="202110000001.0")
    session.add(oa)
    session.flush()

    session.add(OACitation(office_action_id=oa.id, ref_label="对比文件1", ref_publication_number="CN1A"))
    session.add(OACitation(office_action_id=oa.id, ref_label="对比文件1", ref_publication_number="CN2A"))
    with pytest.raises(IntegrityError):
        session.commit()

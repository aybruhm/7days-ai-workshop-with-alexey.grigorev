from pydantic import BaseModel


class EvaluationCheck(BaseModel):
    name: str
    justification: str
    passed: bool


class EvaluationChecklist(BaseModel):
    checklist: list[EvaluationCheck]
    summary: str


class QuestionsList(BaseModel):
    questions: list[str]

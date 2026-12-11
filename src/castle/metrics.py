from pydantic import BaseModel


class EvaluationMetrics(BaseModel):
    accuracy: float
    concept_alignment: float | None
    ce_loss: float

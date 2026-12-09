from pydantic import BaseModel, ConfigDict, Field


# Limits sit a little outside the ranges in sklearn's wine data (alcohol 11.03-14.83,
# flavanoids 0.34-5.08, color_intensity 1.28-13.0, proline 278-1680), so real wines pass
# and impossible or far-off values are rejected before they reach the model.
class WineFeatures(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [{"alcohol": 13.2, "flavanoids": 2.8, "color_intensity": 5.0, "proline": 1000.0}]
        },
    )

    alcohol: float = Field(ge=8.0, le=16.0, description="Alcohol, % by volume")
    flavanoids: float = Field(ge=0.0, le=6.0)
    color_intensity: float = Field(gt=0.0, le=15.0)
    proline: float = Field(ge=0.0, le=2000.0, description="Proline, mg/L")


class WinePrediction(BaseModel):
    prediction: str
    probability: float = Field(ge=0.0, le=1.0)

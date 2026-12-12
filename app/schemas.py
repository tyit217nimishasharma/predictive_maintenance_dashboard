from typing import Optional
from pydantic import BaseModel, Field, ConfigDict

class SensorReading(BaseModel):
    model_config = ConfigDict(extra="forbid")
    machine_id: str = Field(default="MACHINE-01", min_length=1, max_length=64)
    temperature: Optional[float] = Field(default=None, ge=-50, le=250)
    vibration: Optional[float] = Field(default=None, ge=0, le=100)
    pressure: Optional[float] = Field(default=None, ge=0, le=1000)
    rpm: Optional[float] = Field(default=None, ge=0, le=100000)
    current: Optional[float] = Field(default=None, ge=0, le=10000)
    acoustic: Optional[float] = Field(default=None, ge=0, le=200)

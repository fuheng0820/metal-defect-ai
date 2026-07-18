"""Strict schemas for controlled model release actions."""

from __future__ import annotations

from typing import Any,Literal
from pydantic import BaseModel,ConfigDict,Field,model_validator
from backend.app.schemas.training_center import reject_unsafe_tree


class Strict(BaseModel):model_config=ConfigDict(extra="forbid",str_strip_whitespace=True)


class ReleaseCreate(Strict):
    candidate_id:str=Field(min_length=3,max_length=128)
    model_id:str=Field(min_length=3,max_length=80,pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,79}$")
    name:str=Field(min_length=1,max_length=120)
    version:str=Field(min_length=1,max_length=80,pattern=r"^(?:v)?\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?$")
    target_environment:Literal["local_staging","local_production"]="local_staging"
    release_note:str=Field(default="",max_length=2000)
    created_by:str|None=Field(default=None,max_length=120)
    extensions:dict[str,Any]=Field(default_factory=dict)
    @model_validator(mode="after")
    def secure(self):reject_unsafe_tree(self.extensions,"extensions");return self


class ReleaseAction(Strict):
    expected_row_version:int=Field(ge=1)
    expected_assignment_version:int|None=Field(default=None,ge=0)
    target_release_id:str|None=Field(default=None,max_length=128)
    actor_id:str|None=Field(default=None,max_length=120)
    request_id:str|None=Field(default=None,max_length=128)
    note:str=Field(default="",max_length=2000)

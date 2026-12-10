# this file contains validated shared schemas

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DocumentChunk(BaseModel):
    """Validated representation of a document text chunk"""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    chunk_index: int = Field(ge=0)
    page_number: int = Field(ge=1)
    text: str = Field(min_length=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_character_offsets(self):
        if self.char_end <= self.char_start:
            raise ValueError("char_end must br greater than char_start.")

        return self

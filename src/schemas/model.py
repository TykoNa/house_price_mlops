from pydantic import BaseModel, Field


class BaseFeatures(BaseModel):
    med_income_in_block_group: float = Field(serialization_alias="MedInc")
    med_house_age_in_block_group: int = Field(serialization_alias="HouseAge")
    avg_rooms_per_household: float = Field(serialization_alias="AveRooms")
    avg_bedrooms_per_household: float = Field(serialization_alias="AveBedrms")
    population_in_block_group: int = Field(serialization_alias="Population")
    avg_members_per_household: float = Field(serialization_alias="AveOccup")
    latitude_block_group: float = Field(serialization_alias="Latitude")
    longitude_block_group: float = Field(serialization_alias="Longitude")


class ModelFeatures(BaseFeatures): ...


class Prediction(BaseModel):
    med_house_value: float = Field(gt=0)

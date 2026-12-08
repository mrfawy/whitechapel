from sqlalchemy.orm import DeclarativeBase


class OldBase(DeclarativeBase):
    """The declarative base of the old tables, apart from the current models'."""

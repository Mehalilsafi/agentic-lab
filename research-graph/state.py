from operator import add
from typing import Annotated, TypedDict

from models import Brief


class State(TypedDict):
    # With "add": new items go to the end of the list.
    messages: Annotated[list, add]
    pages_read: Annotated[list, add]

    # Without "add": the new value replaces the old one.
    iteration: int
    brief: Brief | None

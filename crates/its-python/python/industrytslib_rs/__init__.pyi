from typing import TypedDict

class Capabilities(TypedDict):
    version: str
    devices: list[str]
    features: list[str]

def capabilities() -> Capabilities: ...

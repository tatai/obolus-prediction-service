from abc import abstractmethod, ABC
from typing import Generic, TypeVar

T = TypeVar('T')


class Builder(ABC, Generic[T]):

    @abstractmethod
    def build(self, count: int) -> T:
        pass

    def build_list(self, count: int) -> list[T]:
        return [self.build(i) for i in range(count)]

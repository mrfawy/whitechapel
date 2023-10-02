from abc import ABCMeta, abstractmethod


class Observable(metaclass=ABCMeta):
    def __init__(self):
        super(Observable, self).__init__()

    @abstractmethod
    def getSpace(self):
        raise NotImplementedError

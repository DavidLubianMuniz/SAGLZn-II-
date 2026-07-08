import torch, abc, logging
from collections import OrderedDict

from torch.utils.data import Dataset as TorchDataset, Subset
from typing import List, Any, Optional

class Dataset(TorchDataset):
    def __init__(self, data_path: Optional[str] = None, transform: Optional[Any] = None, cache_size: int = 50):
        self.data_path = data_path
        self.transform = transform
        self.cache_size = cache_size
        self._cache = OrderedDict()
        
        print("Using per-process manual LRU cache for on-demand item loading with size {}".format(cache_size))

    @abc.abstractmethod
    def _get_length(self) -> int:
        raise NotImplementedError("Subclasses must implement _get_length method to return the length of the dataset.")

    @abc.abstractmethod
    def _get_item_uncached(self, idx: int) -> Any:
        raise NotImplementedError("Subclasses must implement _get_item_uncached to retrieve an item without cache.")

    @abc.abstractmethod
    def get_item_size(self, idx: int) -> int:
        raise NotImplementedError("Subclasses must implement get_item_size to enable balanced sampling.")

    def __getitem__(self, idx: int) -> Any:
        if idx in self._cache:
            item = self._cache[idx]
            self._cache.move_to_end(idx)
        else:
            item = self._get_item_uncached(idx)
            self._cache[idx] = item
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        
        if self.transform:
            item = self.transform(item)
        return item
    
    def __len__(self) -> int:
        return self._get_length()

    def split(self, n_splits: int, shuffle: bool = True, random_seed: Optional[int] = None) -> List[Subset]:
        if n_splits <= 1:
            raise ValueError("n_splits must be greater than 1 for splitting the dataset.")
        
        length  = len(self)
        indices = list(range(length))
        
        if shuffle:
            if random_seed is not None:
                torch.manual_seed(random_seed)
            indices = torch.randperm(length).tolist()
        
        split_size = length // n_splits
        splits = []
        for i in range(n_splits):
            start = i * split_size
            end = (i + 1) * split_size if i < n_splits - 1 else length
            splits.append(Subset(self, indices[start:end]))
        
        return splits
    
    def get_sample(self, n: int = 5) -> List[Any]:
        indices = torch.randperm(len(self))[:n].tolist()
        return [self[idx] for idx in indices]
    
    def summary(self) -> str:
        info = f"Dataset length: {len(self)}\n"
        info += f"Cache size: {self.cache_size}\n"
        info += f"Transform: {self.transform is not None}\n"
        return info
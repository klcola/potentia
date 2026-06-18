"""
H5AD serialization utilities for Potentia framework.

This module provides comprehensive serialization functions to ensure all Potentia
analysis results are compatible with H5AD file format requirements.
"""

import numpy as np
import pandas as pd
from typing import Any, Dict, List, Union, Set
import warnings


class H5ADSerializer:
    """
    Serializer for converting Potentia analysis results to H5AD-compatible formats.
    """
    
    def __init__(self, max_depth: int = 50):
        self.max_depth = max_depth
        self.seen_objects: Set[int] = set()
    
    def serialize(self, data: Any) -> Any:
        """
        Convert data to H5AD-compatible format recursively.
        
        Parameters
        ----------
        data : Any
            Input data to serialize
            
        Returns
        -------
        Any
            H5AD-compatible data
        """
        # Reset seen objects for each serialization
        self.seen_objects.clear()
        return self._serialize_recursive(data, 0)
    
    def _serialize_recursive(self, data: Any, depth: int) -> Any:
        """
        Recursive serialization function.
        
        Parameters
        ----------
        data : Any
            Data to serialize
        depth : int
            Current recursion depth
            
        Returns
        -------
        Any
            Serialized data
        """
        if depth > self.max_depth:
            warnings.warn(f"Max recursion depth reached at {depth}")
            return str(data)
        
        # Handle circular references
        obj_id = id(data)
        if obj_id in self.seen_objects:
            return "[Circular reference detected]"
        self.seen_objects.add(obj_id)
        
        try:
            # Handle basic Python types
            if data is None or isinstance(data, (bool, int, float, str)):
                return data
            
            # Handle NumPy types
            elif isinstance(data, np.integer):
                return int(data)
            elif isinstance(data, np.floating):
                return float(data)
            elif isinstance(data, np.bool_):
                return bool(data)
            elif isinstance(data, np.ndarray):
                return self._serialize_numpy_array(data, depth + 1)
            
            # Handle collections
            elif isinstance(data, dict):
                return self._serialize_dict(data, depth + 1)
            elif isinstance(data, list):
                return self._serialize_list(data, depth + 1)
            elif isinstance(data, tuple):
                return tuple(self._serialize_recursive(item, depth + 1) for item in data)
            elif isinstance(data, set):
                return [self._serialize_recursive(item, depth + 1) for item in sorted(data)]
            
            # Handle pandas objects
            elif isinstance(data, pd.Series):
                return self._serialize_series(data, depth + 1)
            elif isinstance(data, pd.DataFrame):
                return self._serialize_dataframe(data, depth + 1)
            
            # Handle other objects with tolist() method
            elif hasattr(data, 'tolist'):
                return self._serialize_tolist(data, depth + 1)
            
            # Convert to string as last resort
            else:
                return str(data)
                
        finally:
            # Remove from seen objects to avoid false positives in future calls
            if obj_id in self.seen_objects:
                self.seen_objects.remove(obj_id)
    
    def _serialize_numpy_array(self, arr: np.ndarray, depth: int) -> Union[List, str]:
        """Serialize numpy array to H5AD-compatible format."""
        # Handle empty arrays
        if arr.size == 0:
            return []
        
        # Handle arrays with object dtype (likely contain dictionaries)
        if arr.dtype == np.dtype('O'):
            # Convert each element recursively
            return [self._serialize_recursive(item, depth + 1) for item in arr]
        
        # Handle numeric arrays
        try:
            # Convert to list with proper type conversion
            result = arr.tolist()
            
            # Ensure all elements are basic types
            if isinstance(result, list):
                result = [self._serialize_recursive(item, depth + 1) for item in result]
            
            return result
        except Exception as e:
            warnings.warn(f"Failed to serialize numpy array: {e}")
            return str(arr)
    
    def _serialize_dict(self, d: Dict, depth: int) -> Dict:
        """Serialize dictionary to H5AD-compatible format."""
        result = {}
        
        for key, value in d.items():
            # Convert key to string if not already
            str_key = str(key) if not isinstance(key, str) else key
            
            # Ensure key doesn't contain problematic characters
            str_key = str_key.replace('/', '_').replace('\\', '_')
            
            # Serialize value
            result[str_key] = self._serialize_recursive(value, depth + 1)
        
        return result
    
    def _serialize_list(self, lst: List, depth: int) -> List:
        """Serialize list to H5AD-compatible format."""
        result = []
        
        for item in lst:
            # Check if item is a dictionary (problematic for H5AD)
            if isinstance(item, dict):
                # Convert dictionary to serializable format
                serialized_item = self._serialize_recursive(item, depth + 1)
                
                # If it's still a dict, convert to string representation
                if isinstance(serialized_item, dict):
                    # Convert to string to avoid object dtype arrays
                    result.append(str(serialized_item))
                else:
                    result.append(serialized_item)
            else:
                # Serialize other types
                result.append(self._serialize_recursive(item, depth + 1))
        
        return result
    
    def _serialize_series(self, series: pd.Series, depth: int) -> Dict:
        """Serialize pandas Series to H5AD-compatible format."""
        return {
            'values': self._serialize_recursive(series.values, depth + 1),
            'index': self._serialize_recursive(series.index.tolist(), depth + 1),
            'name': str(series.name) if series.name is not None else None,
            'dtype': str(series.dtype)
        }
    
    def _serialize_dataframe(self, df: pd.DataFrame, depth: int) -> Dict:
        """Serialize pandas DataFrame to H5AD-compatible format."""
        return {
            'columns': self._serialize_recursive(df.columns.tolist(), depth + 1),
            'index': self._serialize_recursive(df.index.tolist(), depth + 1),
            'values': self._serialize_recursive(df.values, depth + 1),
            'shape': list(df.shape)
        }
    
    def _serialize_tolist(self, obj: Any, depth: int) -> Any:
        """Serialize objects with tolist() method."""
        try:
            result = obj.tolist()
            return self._serialize_recursive(result, depth + 1)
        except Exception as e:
            warnings.warn(f"Failed to serialize object with tolist(): {e}")
            return str(obj)


def ensure_h5ad_compatible(data: Any) -> Any:
    """
    Convenience function to ensure data is H5AD-compatible.
    
    Parameters
    ----------
    data : Any
        Data to serialize
        
    Returns
    -------
    Any
        H5AD-compatible data
    """
    serializer = H5ADSerializer()
    return serializer.serialize(data)


def validate_h5ad_compatibility(data: Any, path: str = "") -> List[str]:
    """
    Validate if data is H5AD-compatible and return any issues found.
    
    Parameters
    ----------
    data : Any
        Data to validate
    path : str
        Current path in data structure for error reporting
        
    Returns
    -------
    List[str]
        List of validation issues found
    """
    issues = []
    
    def _validate_recursive(obj: Any, current_path: str, depth: int = 0):
        if depth > 50:
            issues.append(f"Max recursion depth reached at {current_path}")
            return
        
        # Check for problematic types
        if isinstance(obj, np.integer):
            issues.append(f"NumPy integer at {current_path}: {type(obj)}")
        elif isinstance(obj, np.floating):
            issues.append(f"NumPy float at {current_path}: {type(obj)}")
        elif isinstance(obj, np.bool_):
            issues.append(f"NumPy bool at {current_path}: {type(obj)}")
        elif isinstance(obj, dict):
            # Check for non-string keys
            for key in obj.keys():
                if not isinstance(key, str):
                    issues.append(f"Non-string key at {current_path}.{key}: {type(key)}")
            
            # Recursively check values
            for key, value in obj.items():
                _validate_recursive(value, f"{current_path}.{key}", depth + 1)
        elif isinstance(obj, list):
            # Check for lists of dictionaries (problematic)
            if obj and all(isinstance(item, dict) for item in obj):
                issues.append(f"List of dictionaries at {current_path}")
            
            # Check each item
            for i, item in enumerate(obj):
                _validate_recursive(item, f"{current_path}[{i}]", depth + 1)
    
    _validate_recursive(data, path or "root")
    return issues


def serialize_analysis_results(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Serialize Potentia analysis results for H5AD storage.
    
    Parameters
    ----------
    results : Dict[str, Any]
        Analysis results to serialize
        
    Returns
    -------
    Dict[str, Any]
        Serialized results
    """
    serialized = {}
    
    for key, value in results.items():
        try:
            serialized[key] = ensure_h5ad_compatible(value)
        except Exception as e:
            warnings.warn(f"Failed to serialize {key}: {e}")
            # Fallback: convert to string
            serialized[key] = str(value)
    
    return serialized


# Global serializer instance for convenience
_serializer = H5ADSerializer()


def make_h5ad_compatible(data: Any) -> Any:
    """
    Global convenience function to make data H5AD-compatible.
    
    Parameters
    ----------
    data : Any
        Data to serialize
        
    Returns
    -------
    Any
        H5AD-compatible data
    """
    return _serializer.serialize(data)
"""
Plugin system for Potentia.

This module provides the plugin infrastructure for Potentia.
Plugins are independent subpackages that extend Potentia's functionality.

Each plugin must be a subdirectory in this package with:
- __init__.py: Must define setup_parser(parser) and run(adata, args) functions

Available plugins:
- embedding: Visualization of Potentia embeddings
- vector_field: Compute vector field in embedding space
"""

import importlib
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional


def get_available_plugins() -> List[str]:
    """
    Get list of available plugin names.

    Returns
    -------
    plugins : list
        List of plugin names that can be loaded.
    """
    plugins = []
    plugins_dir = Path(__file__).parent

    for item in plugins_dir.iterdir():
        if item.is_dir() and not item.name.startswith('_'):
            # Check if it has __init__.py
            init_file = item / '__init__.py'
            if init_file.exists():
                plugins.append(item.name)

    return sorted(plugins)


def load_plugin(plugin_name: str):
    """
    Load a plugin by name.

    Parameters
    ----------
    plugin_name : str
        Name of the plugin to load.

    Returns
    -------
    plugin : module
        The loaded plugin module.

    Raises
    ------
    ImportError
        If the plugin cannot be found or loaded.
    """
    available = get_available_plugins()
    if plugin_name not in available:
        raise ImportError(
            f"Plugin '{plugin_name}' not found. "
            f"Available plugins: {available}"
        )

    try:
        plugin_module = importlib.import_module(
            f'potentia.plugins.{plugin_name}'
        )
        return plugin_module
    except Exception as e:
        raise ImportError(f"Failed to load plugin '{plugin_name}': {e}")


def validate_plugin(plugin_module) -> bool:
    """
    Validate that a plugin module has the required interface.

    Parameters
    ----------
    plugin_module : module
        The plugin module to validate.

    Returns
    -------
    valid : bool
        True if the plugin has the required interface.

    Raises
    ------
    AttributeError
        If the plugin is missing required functions.
    """
    required_functions = ['setup_parser', 'run']

    for func_name in required_functions:
        if not hasattr(plugin_module, func_name):
            raise AttributeError(
                f"Plugin '{plugin_module.__name__}' is missing required "
                f"function '{func_name}'"
            )
        if not callable(getattr(plugin_module, func_name)):
            raise AttributeError(
                f"Plugin '{plugin_module.__name__}' has '{func_name}' "
                f"but it is not callable"
            )

    return True


def get_plugin_info(plugin_name: str) -> Dict[str, Any]:
    """
    Get information about a plugin.

    Parameters
    ----------
    plugin_name : str
        Name of the plugin.

    Returns
    -------
    info : dict
        Dictionary with plugin information.
    """
    try:
        plugin = load_plugin(plugin_name)
        return {
            'name': plugin_name,
            'loaded': True,
            'description': plugin.__doc__ or 'No description available',
        }
    except Exception as e:
        return {
            'name': plugin_name,
            'loaded': False,
            'error': str(e),
        }


__all__ = [
    'get_available_plugins',
    'load_plugin',
    'validate_plugin',
    'get_plugin_info',
]

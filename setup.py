"""
Setup script for Potentia package.
"""

from setuptools import setup, find_packages
import os

# Read the README for long description
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements
with open("requirements.txt", "r") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="potentia",
    version="0.1.0",
    author="Potentia Development Team",
    author_email="potentia@example.com",
    description="A computational framework for inferring cell state dynamics from single-cell transcriptomics",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/potentia",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "gpu": [
            "torch>=1.10.0",
            "faiss-gpu>=1.7.0",
        ],
        "viz": [
            "seaborn>=0.11.0",
            "plotly>=5.10.0",
            "kaleido>=0.2.1",
        ],
        "dev": [
            "pytest>=7.0.0",
            "black>=22.0.0",
            "mypy>=0.950",
            "flake8>=4.0.0",
            "pytest-cov>=3.0.0",
        ],
        "all": [
            "torch>=1.10.0",
            "faiss-gpu>=1.7.0",
            "seaborn>=0.11.0",
            "plotly>=5.10.0",
            "kaleido>=0.2.1",
            "pytest>=7.0.0",
            "black>=22.0.0",
            "mypy>=0.950",
            "flake8>=4.0.0",
            "pytest-cov>=3.0.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "potentia=potentia.__main__:main",
        ],
    },
    include_package_data=True,
    package_data={
        "potentia": ["docs/*.md", "tests/*.py"],
    },
    keywords=[
        "single-cell",
        "trajectory-inference", 
        "spectral-analysis",
        "pseudotime",
        "branching-analysis",
        "bioinformatics",
        "computational-biology"
    ],
    project_urls={
        "Documentation": "https://potentia.readthedocs.io",
        "Source": "https://github.com/yourusername/potentia",
        "Tracker": "https://github.com/yourusername/potentia/issues",
    },
)
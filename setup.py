"""
Setup script for MedCausalX.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="medcausalx",
    version="0.1.0",
    author="MedCausalX Team",
    author_email="your-email@domain.com",
    description="Adaptive Causal Reasoning for Trustworthy Medical Vision-Language Models",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/MedCausalX",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "isort>=5.12.0",
        ],
        "flash-attn": [
            "flash-attn>=2.3.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "medcausalx-train=scripts.train_sft:main",
            "medcausalx-eval=scripts.evaluate:main",
            "medcausalx-infer=scripts.inference:main",
        ],
    },
)
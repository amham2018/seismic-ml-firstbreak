from setuptools import setup, find_packages
setup(
    name="seismic-ml-firstbreak",
    version="1.0.0",
    packages=find_packages(),
    install_requires=["numpy>=1.20.0", "scipy>=1.7.0"],
    python_requires=">=3.8",
    author="Senior Geophysicist",
    description="seismic-ml-firstbreak — seismic data processing & imaging toolkit",
    license="Proprietary",
    license_files=["LICENSE"],
)

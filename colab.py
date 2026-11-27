import imgcheck
from importlib.metadata import metadata, version

print("Package imported successfully!")

print("Version:", version("imgcheck"))

meta = metadata("imgcheck")

print("Package Name:", meta["Name"])
print("Author:", meta.get("Author"))
print("Author Email:", meta.get("Author-email"))
print("License:", meta.get("License"))
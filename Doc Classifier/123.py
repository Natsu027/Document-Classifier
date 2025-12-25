import easyocr

# Create reader for English
reader = easyocr.Reader(['en'])

# Read text from image
result = reader.readtext("image.jpg", detail=0)

# Print extracted text
for line in result:
    print(line)


# Colour Palette Extractor (web app)

An unsupervised machine learning web app. Upload any picture and **K-means clustering** finds its main colours. You get a palette with hex codes and shares, plus a copy of the picture repainted with only those colours, so you can see what the clustering did.

![Screenshot of the app showing a sunset picture, the same picture repainted with 5 colours, and its 5-colour palette](screenshot.png)

**Method:** K-means clustering of the pixel colours (scikit-learn). Every pixel is a point in red-green-blue space, and K-means groups similar points. Each group's centre is a palette colour, and the group's size is that colour's share of the picture.
**Data:** none to train on. It works on whatever image you give it.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

It opens with a made-up sunset picture so you can try it straight away. To run the tests:

```bash
pip install pytest
pytest
```

## How I checked it
This project has no accuracy score, because there is no "correct" palette for a photo. Instead, it is tested by building images where the right answer is known:

- **10 automated tests** (`tests/test_palette.py`, all passing). An image of three stripes (50% red, 30% green, 20% blue) must give back exactly those colours and shares. Other tests check that the shares add up to 100% and are sorted, that results are identical every run, that asking for more colours than the image has returns fewer, and that one-colour, one-pixel, greyscale, transparent, very large and phone-rotated (EXIF) images all work.
- **A real browser check.** I uploaded a three-stripe image of known colours to the running app, and it returned #DC1E1E, #1EB43C and #283CC8, exactly the (220, 30, 30), (30, 180, 60) and (40, 60, 200) I had drawn. Uploading a text file renamed to `.png` gives a friendly error message instead of a crash.

**Things you may notice**
- On a 3-colour image with the slider set to 5, two small extra colours (1 to 2%) appear. They are blended colours along the stripe edges, made when the picture is shrunk. Use a smaller number of colours, or notice that the shares are slightly off (49 / 28 / 20 instead of 50 / 30 / 20) because of this.
- The palette depends on how many colours you ask for. There is no single right number.

## Files
- `palette.py` finds the colours (`extract`), repaints the picture (`recolour`), and has small helpers
- `app.py` is the Streamlit web page
- `tests/test_palette.py` has the automated tests
- `requirements.txt` lists the libraries

## Limitations
- Colours are grouped in RGB space, which does not match how people see colour. Two shades that look different can be grouped together, and the opposite. Grouping in the LAB colour space would be closer to human vision.
- K-means can be pulled towards large flat areas (a sky, a wall), so a small but eye-catching colour may be left out unless you ask for more colours.
- The picture is shrunk to 150 pixels first for speed, so very fine details are not used.
- Results use a fixed random seed, so they are repeatable. A different seed could give slightly different colours.

## Ideas to improve
- Cluster in the LAB colour space and compare the palettes
- Let the user click a palette colour to copy its hex code, or download the palette as an image
- Compare with another method, such as median cut or a Gaussian mixture
- Deploy it free on [Streamlit Community Cloud](https://streamlit.io/cloud)

//go:generate bash -c "rm -f CH01_SEC06_1*.jpeg"
//go:generate gd -o CH01_SEC06_1.md CH01_SEC06_1.go

package main

import (
	"bufio"
	"compress/zlib"
	"encoding/binary"
	"fmt"
	"image"
	"image/color"
	"io"
	"log"
	"math"
	"os"
	"path/filepath"

	drawimg "golang.org/x/image/draw"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/mat"
)

func main() {
	path := filepath.FromSlash("../DATA/allFaces.mat")
	const miUINT8 = 2
	pixels, _, faces := readMAT(path, "faces", miUINT8)
	_, _, nFaces := readMAT(path, "nfaces", miUINT8)

	// Split the images by person
	people := make([][]mat.Matrix, len(nFaces))
	for i, n := range nFaces {
		for range n {
			people[i] = append(people[i], face(float64s(faces[:pixels])))
			faces = faces[pixels:]
		}
	}

	var first []mat.Matrix
	for _, images := range people[:36] {
		first = append(first, images[0])
	}
	show.JPEG(collage(first, 6), nil, "", "First image of each of the first 36 people")

	for i, images := range people {
		show.JPEG(collage(images, 8), nil, "", fmt.Sprintf("Person %d", i+1))
	}
}

/*{md}
The code below is helper code only.
*/

// readMAT returns the dimensions and column-major elements of the named matrix
// in the MATLAB 5 MAT-file at path. The elements are the little-endian bytes of
// the values, which must be stored as the given type.
func readMAT(path, name string, typ uint32) (rows, cols int, data []byte) {
	const (
		headerLen    = 128
		miMATRIX     = 14
		miCOMPRESSED = 15
	)

	f, err := os.Open(path)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	r := bufio.NewReader(f)
	_, err = r.Discard(headerLen)
	if err != nil {
		log.Fatal(err)
	}

	for {
		var tag struct{ Type, Len uint32 }
		err := binary.Read(r, binary.LittleEndian, &tag)
		if err == io.EOF {
			log.Fatalf("no variable %s in %s", name, path)
		}
		if err != nil {
			log.Fatal(err)
		}
		variable := io.LimitReader(r, int64(tag.Len))
		elem := variable
		if tag.Type == miCOMPRESSED {
			elem, err = zlib.NewReader(variable)
			if err != nil {
				log.Fatal(err)
			}
			err = binary.Read(elem, binary.LittleEndian, &tag)
			if err != nil {
				log.Fatal(err)
			}
		}
		if tag.Type != miMATRIX {
			log.Fatalf("unexpected element type %d in %s", tag.Type, path)
		}

		readElement(elem) // Array flags.
		_, dims := readElement(elem)
		_, gotName := readElement(elem)
		if string(gotName) == name {
			gotType, data := readElement(elem)
			if gotType != typ || len(dims) != 8 {
				log.Fatalf("%s is not a matrix with element type %d", name, typ)
			}
			rows := int(binary.LittleEndian.Uint32(dims[:4]))
			cols := int(binary.LittleEndian.Uint32(dims[4:]))
			return rows, cols, data
		}

		_, err = io.Copy(io.Discard, variable)
		if err != nil {
			log.Fatal(err)
		}
	}
}

// readElement returns the type and data of the next MAT-file data element.
func readElement(r io.Reader) (typ uint32, data []byte) {
	var tag [8]byte
	_, err := io.ReadFull(r, tag[:])
	if err != nil {
		log.Fatal(err)
	}
	typ = binary.LittleEndian.Uint32(tag[:4])
	if n := typ >> 16; n != 0 {
		// Elements of up to four bytes are held in the tag.
		return typ & 0xffff, tag[4 : 4+n]
	}
	n := int(binary.LittleEndian.Uint32(tag[4:]))
	data = make([]byte, (n+7)/8*8) // Elements are padded to eight bytes.
	_, err = io.ReadFull(r, data)
	if err != nil {
		log.Fatal(err)
	}
	return typ, data[:n]
}

// float64s returns the elements of b as floating point values.
func float64s(b []byte) []float64 {
	dst := make([]float64, len(b))
	for i, v := range b {
		dst[i] = float64(v)
	}
	return dst
}

// face returns the image held in the column-major pixels in v.
func face(v []float64) mat.Matrix {
	return mat.NewDense(faceCols, faceRows, v).T()
}

// collage returns a square grid of images with n images on each side. Places
// without an image are black.
func collage(images []mat.Matrix, n int) image.Image {
	dst := mat.NewDense(n*faceRows, n*faceCols, nil)
	for i, img := range images {
		r, c := i/n*faceRows, i%n*faceCols
		dst.Slice(r, r+faceRows, c, c+faceCols).(*mat.Dense).Copy(img)
	}
	return scaled(grayImage(dst, mat.Min(dst), mat.Max(dst)), 600)
}

// Dimensions of the images in allFaces.mat.
const (
	faceRows = 192
	faceCols = 168
)

// grayImage returns a rendered as an image with min shown as black and max as
// white. Values outside this range are clamped.
func grayImage(a mat.Matrix, min, max float64) image.Image {
	r, c := a.Dims()
	img := image.NewGray(image.Rect(0, 0, c, r))
	for i := 0; i < r; i++ {
		for j := 0; j < c; j++ {
			v := 255 * (a.At(i, j) - min) / (max - min)
			img.SetGray(j, i, color.Gray{Y: uint8(math.Min(math.Max(0, v), 255))})
		}
	}
	return img
}

func scaled(img image.Image, max int) image.Image {
	rect := img.Bounds()
	dx, dy := rect.Dx(), rect.Dy()
	switch {
	case dx < dy:
		dx, dy = dx*max/dy, max
	case dy < dx:
		dx, dy = max, dy*max/dx
	default:
		dx, dy = max, max
	}
	scaled := image.NewRGBA(image.Rect(0, 0, dx, dy))
	drawimg.NearestNeighbor.Scale(scaled, scaled.Bounds(), img, rect, drawimg.Over, nil)
	return scaled
}

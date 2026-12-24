//go:generate bash -c "rm -f CH01_SEC06_2_3_4*.png"
//go:generate gd -o CH01_SEC06_2_3_4.md CH01_SEC06_2_3_4.go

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

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/stat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	path := filepath.FromSlash("../DATA/allFaces.mat")
	const miUINT8 = 2
	pixels, _, faces := readMAT(path, "faces", miUINT8)
	_, _, nFaces := readMAT(path, "nfaces", miUINT8)

	// The images of person i are from start[i] up to start[i+1].
	start := make([]int, len(nFaces)+1)
	for i, n := range nFaces {
		start[i+1] = start[i] + int(n)
	}

	// We use the first 36 people for training data
	x := images(faces, pixels, 0, start[36])
	avgFace := mat.NewVecDense(pixels, nil)
	for i := 0; i < pixels; i++ {
		avgFace.SetVec(i, stat.Mean(x.RawRowView(i), nil))
	}

	// Compute eigenfaces on mean-subtracted training data
	subtract(x, avgFace)
	var svd mat.SVD
	ok := svd.Factorize(x, mat.SVDThinU)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	var u mat.Dense
	svd.UTo(&u)

	img := vgimg.New(16*vg.Centimeter, 10*vg.Centimeter)
	drawTiles(draw.New(img), 2,
		imagePlot("Average face", face(avgFace.RawVector().Data)),
		imagePlot("First eigenface", face(mat.Col(nil, 0, &u))),
	)
	show.PNG(img.Image(), "", "")

	// Now show eigenface reconstruction of image that was omitted from training set
	testFace := images(faces, pixels, start[36], start[36]+1) // First face of person 37
	recon := []*plot.Plot{imagePlot("Original image", face(mat.Col(nil, 0, testFace)))}
	subtract(testFace, avgFace)
	for _, r := range []int{25, 50, 100, 200, 400, 800, 1600} {
		uR := u.Slice(0, pixels, 0, r)
		var alpha, reconFace mat.VecDense
		alpha.MulVec(uR.T(), testFace.ColView(0))
		reconFace.MulVec(uR, &alpha)
		reconFace.AddVec(avgFace, &reconFace)
		recon = append(recon, imagePlot(fmt.Sprintf("r = %d", r), face(reconFace.RawVector().Data)))
	}
	img = vgimg.New(32*vg.Centimeter, 20*vg.Centimeter)
	drawTiles(draw.New(img), 4, recon...)
	show.PNG(img.Image(), "", "")

	/*{md}
	The signs of singular vectors are arbitrary, so the eigenface above may be a
	negative of the one found by other software, and either axis of the plot below
	may be reversed.
	*/

	// Project person 2 and 7 onto PC5 and PC6
	p := plot.New()
	p.X.Label.Text = "PC5"
	p.Y.Label.Text = "PC6"
	p.Legend.Top = true
	for _, person := range []struct {
		num   int
		color color.Color
		glyph draw.GlyphDrawer
	}{
		{2, color.Black, draw.BoxGlyph{}},
		{7, color.RGBA{R: 255, A: 255}, draw.PyramidGlyph{}},
	} {
		x := images(faces, pixels, start[person.num-1], start[person.num])
		subtract(x, avgFace)
		var coords mat.Dense
		coords.Mul(u.Slice(0, pixels, 4, 6).T(), x)
		points, err := plotter.NewScatter(slicesToXYs(coords.RawRowView(0), coords.RawRowView(1)))
		if err != nil {
			log.Fatal(err)
		}
		points.GlyphStyle = draw.GlyphStyle{Color: person.color, Radius: 3, Shape: person.glyph}
		p.Add(points)
		p.Legend.Add(fmt.Sprintf("Person %d", person.num), points)
	}
	img = vgimg.New(14*vg.Centimeter, 14*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")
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

// images returns a matrix with columns holding the pixels of the images in faces
// with indices from i up to j.
func images(faces []byte, pixels, i, j int) *mat.Dense {
	dst := mat.NewDense(pixels, j-i, nil)
	dst.Apply(func(r, c int, _ float64) float64 { return float64(faces[(i+c)*pixels+r]) }, dst)
	return dst
}

// subtract subtracts v from each of the columns of a.
func subtract(a *mat.Dense, v *mat.VecDense) {
	a.Apply(func(i, _ int, x float64) float64 { return x - v.AtVec(i) }, a)
}

// drawTiles draws the plots in p to dc as a grid with the given number of
// columns.
func drawTiles(dc draw.Canvas, cols int, p ...*plot.Plot) {
	tiles := draw.Tiles{
		Rows: (len(p) + cols - 1) / cols, Cols: cols,
		PadX: 5 * vg.Millimeter, PadY: 5 * vg.Millimeter,
	}
	for i, p := range p {
		p.Draw(tiles.At(dc, i%cols, i/cols))
	}
}

// imagePlot returns a plot of a as a gray scale image covering its full range.
func imagePlot(title string, a mat.Matrix) *plot.Plot {
	p := plot.New()
	p.Title.Text = title
	p.HideAxes()
	r, c := a.Dims()
	p.Add(plotter.NewImage(grayImage(a, mat.Min(a), mat.Max(a)), 0, 0, float64(c), float64(r)))
	return p
}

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

// face returns the image held in the column-major pixels in v.
func face(v []float64) mat.Matrix {
	return mat.NewDense(faceCols, faceRows, v).T()
}

// Dimensions of the images in allFaces.mat.
const (
	faceRows = 192
	faceCols = 168
)

func slicesToXYs(x, y []float64) plotter.XYs {
	if len(x) != len(y) {
		log.Fatalf("mismatched data lengths %d != %d", len(x), len(y))
	}
	xy := make(plotter.XYs, len(x))
	for i := range x {
		xy[i] = plotter.XY{X: x[i], Y: y[i]}
	}
	return xy
}

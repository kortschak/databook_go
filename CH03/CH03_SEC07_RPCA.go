//go:generate bash -c "rm -f CH03_SEC07_RPCA*.png"
//go:generate gd -o CH03_SEC07_RPCA.md CH03_SEC07_RPCA.go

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

	x := mat.NewDense(pixels, int(nFaces[0]), nil)
	x.Apply(func(i, j int, _ float64) float64 { return float64(faces[j*pixels+i]) }, x)
	l, s := rpca(x)

	for _, k := range []int{3, 4, 14, 15, 17, 18, 19, 20, 21, 32, 43} {
		k-- // The images are numbered from one.
		img := vgimg.New(21*vg.Centimeter, 8.5*vg.Centimeter)
		drawTiles(draw.New(img), 3,
			imagePlot("X", face(mat.Col(nil, k, x))),
			imagePlot("L", face(mat.Col(nil, k, l))),
			imagePlot("S", face(mat.Col(nil, k, s))),
		)
		show.PNG(img.Image(), "", fmt.Sprintf("Image %d", k+1))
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

// rpca returns the low rank matrix l and sparse matrix s that sum to x, found by
// robust principal component analysis.
func rpca(x *mat.Dense) (l, s *mat.Dense) {
	const maxIter = 1000
	r, c := x.Dims()
	var sum float64
	for _, v := range x.RawMatrix().Data {
		sum += math.Abs(v)
	}
	mu := float64(r*c) / (4 * sum)
	lambda := 1 / math.Sqrt(float64(max(r, c)))
	thresh := 1e-7 * mat.Norm(x, 2)

	l = mat.NewDense(r, c, nil)
	s = mat.NewDense(r, c, nil)
	y := mat.NewDense(r, c, nil) // Lagrange multipliers divided by mu.
	var resid mat.Dense
	for i := 0; i < maxIter; i++ {
		l.Sub(x, s)
		l.Add(l, y)
		shrinkSingular(l, 1/mu)

		s.Sub(x, l)
		s.Add(s, y)
		s.Apply(func(_, _ int, v float64) float64 { return shrink(v, lambda/mu) }, s)

		resid.Sub(x, l)
		resid.Sub(&resid, s)
		y.Add(y, &resid)
		if mat.Norm(&resid, 2) <= thresh {
			break
		}
	}
	return l, s
}

// shrinkSingular shrinks the singular values of a by tau.
//
// There are far fewer columns than rows in a, so rather than finding the SVD
// of a, U*S*V', it is faster to find S² and V as the eigenvalues and
// eigenvectors of the small matrix a'*a. The result is then a*V*W*V' where W
// holds the shrunken singular values divided by the original values.
func shrinkSingular(a *mat.Dense, tau float64) {
	_, n := a.Dims()
	var gram mat.Dense
	gram.Mul(a.T(), a)
	var eig mat.EigenSym
	ok := eig.Factorize(mat.NewSymDense(n, gram.RawMatrix().Data), true)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	var v, w, dst mat.Dense
	eig.VectorsTo(&v)
	vals := eig.Values(nil)
	w.Apply(func(_, j int, x float64) float64 {
		sigma := math.Sqrt(math.Max(vals[j], 0))
		if sigma <= tau {
			return 0
		}
		return x * (1 - tau/sigma)
	}, &v)
	w.Mul(&w, v.T())
	dst.Mul(a, &w)
	a.Copy(&dst)
}

// shrink returns x moved towards zero by tau, stopping at zero.
func shrink(x, tau float64) float64 {
	if math.Abs(x) <= tau {
		return 0
	}
	return x - math.Copysign(tau, x)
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

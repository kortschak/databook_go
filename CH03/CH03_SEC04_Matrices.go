//go:generate bash -c "rm -f CH03_SEC04_Matrices*.png"
//go:generate gd -o CH03_SEC04_Matrices.md CH03_SEC04_Matrices.go

package main

import (
	"bufio"
	"compress/zlib"
	"encoding/binary"
	"image"
	"image/color"
	"io"
	"log"
	"math/rand"
	"os"
	"path/filepath"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/dsp/fourier"
	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/optimize/convex/lp"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/palette"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	colors := readColors(filepath.FromSlash("../DATA/CC2.mat"))
	p := 14
	n := 32
	rnd := rand.New(rand.NewSource(1))

	// Plot Psi
	psi := dctMatrix(n)
	show.PNG(matrixImage(psi, colors), "", "Psi")

	// Plot C
	perm := rnd.Perm(n)[:p]
	c := mat.NewDense(p, n, nil)
	for i, j := range perm {
		c.Set(i, j, 1) // compressed measurement
	}
	show.PNG(matrixImage(c, colors), "", "C")

	// Plot Theta
	var theta mat.Dense
	theta.Mul(c, psi)
	show.PNG(matrixImage(&theta, colors), "", "Theta")

	// Plot s, y
	s := mat.NewVecDense(n, nil)
	s.SetVec(2, 1.4)
	s.SetVec(13, 0.7)
	s.SetVec(27, 2.2)
	var y mat.VecDense
	y.MulVec(&theta, s)

	var svd mat.SVD
	ok := svd.Factorize(&theta, mat.SVDThin)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	var sL2 mat.VecDense
	svd.SolveVecTo(&sL2, &y, svd.Rank(1e-15))

	/*{md}
	NumPy's `lstsq` finds the solution with the smallest L2 norm, so in Python
	`sbackslash` is the same as `sL2`. This is also true of Gonum's `SolveVec`. The
	Python code finds the solution with the smallest L1 norm but does not plot it.
	It is added here to show that it recovers `s`.
	*/

	var sBackslash mat.VecDense
	err := sBackslash.SolveVec(&theta, &y)
	if err != nil {
		log.Fatal(err)
	}
	sL1 := mat.NewVecDense(n, minL1(&theta, y.RawVector().Data))

	img := vgimg.New(18*vg.Centimeter, 9*vg.Centimeter)
	dc := draw.New(img)
	vectors := []struct {
		name string
		v    mat.Matrix
	}{
		{"s", s}, {"sL2", &sL2}, {"sbackslash", &sBackslash}, {"sL1", sL1}, {"y", &y},
	}
	tiles := draw.Tiles{Rows: 1, Cols: len(vectors), PadX: 5 * vg.Millimeter}
	for i, v := range vectors {
		vp := matrixPlot(v.v, colors)
		vp.Title.Text = v.name
		vp.Draw(tiles.At(dc, i, 0))
	}
	show.PNG(img.Image(), "", "s, solutions for s, and y")

	// Plot C and Theta (2) - Gaussian Random
	c.Apply(func(_, _ int, _ float64) float64 { return rnd.NormFloat64() }, c)
	show.PNG(matrixImage(c, colors), "", "C (Gaussian random)")
	theta.Mul(c, psi)
	show.PNG(matrixImage(&theta, colors), "", "Theta (Gaussian random)")

	// Plot C and Theta (3) - Bernoulli Random
	c.Apply(func(_, _ int, _ float64) float64 { return indicator(rnd.NormFloat64() > 0) }, c)
	show.PNG(matrixImage(c, colors), "", "C (Bernoulli random)")
	theta.Mul(c, psi)
	show.PNG(matrixImage(&theta, colors), "", "Theta (Bernoulli random)")

	// Plot C and Theta (4) - Sparse Bernoulli
	c.Apply(func(_, _ int, _ float64) float64 { return indicator(rnd.NormFloat64() > 1) }, c)
	show.PNG(matrixImage(c, colors), "", "C (sparse Bernoulli)")
	theta.Mul(c, psi)
	show.PNG(matrixImage(&theta, colors), "", "Theta (sparse Bernoulli)")

	// Bad C and Theta (5) - DCT Meas
	c.Copy(psi.Slice(0, n, n-p, n).T()) // compressed measurement
	show.PNG(matrixImage(c, colors), "", "C (DCT measurement)")
	theta.Mul(c, psi)
	show.PNG(matrixImage(&theta, colors), "", "Theta (DCT measurement)")
	y.MulVec(&theta, s)
	show.PNG(matrixImage(&y, colors), "", "y (DCT measurement)")
}

/*{md}
The code below is helper code only.
*/

// readColors returns the colors in the CC matrix in the MAT-file at path.
func readColors(path string) colorTable {
	const miDOUBLE = 9
	rows, cols, data := readMAT(path, "CC", miDOUBLE)
	rgb := make([]float64, rows*cols)
	_, err := binary.Decode(data, binary.LittleEndian, rgb)
	if err != nil {
		log.Fatal(err)
	}
	colors := make(colorTable, rows)
	for i := range colors {
		colors[i] = color.RGBA{
			R: uint8(255 * rgb[i]),
			G: uint8(255 * rgb[i+rows]),
			B: uint8(255 * rgb[i+2*rows]),
			A: 255,
		}
	}
	return colors
}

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

type colorTable []color.Color

func (t colorTable) Colors() []color.Color { return t }

// dctMatrix returns the n×n type II discrete cosine transform of the identity
// matrix. This is the transform used by SciPy's dct; Gonum's DCT is type I.
func dctMatrix(n int) *mat.Dense {
	psi := mat.NewDense(n, n, nil)
	fft := fourier.NewQuarterWaveFFT(n)
	for i := 0; i < n; i++ {
		row := psi.RawRowView(i)
		row[i] = 0.5 // CosSequence gives twice SciPy's type II transform.
		fft.CosSequence(row, row)
	}
	return psi
}

func matrixImage(m mat.Matrix, colors palette.Palette) image.Image {
	const width = 15 * vg.Centimeter
	r, c := m.Dims()
	img := vgimg.New(width, width*vg.Length(r)/vg.Length(max(r, c)))
	matrixPlot(m, colors).Draw(draw.New(img))
	return img.Image()
}

// matrixPlot returns a plot of the elements of m with the first row at the top.
func matrixPlot(m mat.Matrix, colors palette.Palette) *plot.Plot {
	p := plot.New()
	p.HideAxes()
	p.Add(plotter.NewHeatMap(grid{m}, colors))
	return p
}

// grid is the elements of a matrix with rows numbered from the bottom.
type grid struct {
	data mat.Matrix
}

func (g grid) Dims() (c, r int) { r, c = g.data.Dims(); return c, r }
func (g grid) Z(c, r int) float64 {
	rows, _ := g.data.Dims()
	return g.data.At(rows-1-r, c)
}
func (g grid) X(c int) float64 { return float64(c) }
func (g grid) Y(r int) float64 { return float64(r) }

// minL1 returns the s with the smallest L1 norm that satisfies theta*s = y.
//
// The problem is solved as a linear program by writing s as the difference of
// two vectors with no negative elements and minimizing the sum of both.
func minL1(theta *mat.Dense, y []float64) []float64 {
	_, n := theta.Dims()
	var neg, a mat.Dense
	neg.Scale(-1, theta)
	a.Augment(theta, &neg)
	c := make([]float64, 2*n)
	floats.AddConst(1, c)
	_, parts, err := lp.Simplex(c, &a, y, 1e-10, nil)
	if err != nil {
		log.Fatal(err)
	}
	return floats.SubTo(make([]float64, n), parts[:n], parts[n:])
}

// indicator returns one if b is true and zero otherwise.
func indicator(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

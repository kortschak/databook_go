//go:generate bash -c "rm -f CH09_SEC02_2_BalancedTruncation*.png"
//go:generate gd -o CH09_SEC02_2_BalancedTruncation.md CH09_SEC02_2_BalancedTruncation.go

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
	"math/cmplx"
	"os"
	"path/filepath"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	path := filepath.FromSlash("../DATA/testSys_ABCD.mat")
	sysFull := system{
		a: readDoubles(path, "A"),
		b: readDoubles(path, "B"),
		c: readDoubles(path, "C"),
		d: readDoubles(path, "D"),
	}
	const r = 10 // Reduced model order

	/*{md}
	Gonum does not provide Gramians, Hankel singular values or model reduction. The
	`gramianFactor` function in the helper code below finds a factor, L, of each
	Gramian, W = LLᵀ. The Hankel singular values are the singular values of LoᵀLc, and
	its singular vectors give the balancing transformation.
	*/

	Lc := gramianFactor(sysFull.a, sysFull.b)         // Controllability
	Lo := gramianFactor(sysFull.a.T(), sysFull.c.T()) // Observability

	/*{md}
	## Plot Hankel Singular Values

	The Python code fails here with an error saying that the system is unstable, and
	does not make this plot. The system is stable, since all the eigenvalues of A are
	inside the unit circle. The plot is like Figure 9.3 in the book, but the book gives
	92.9% for the first ten values, so its random system is probably not the one in the
	data file.

	The values in the book stop decreasing at about 10⁻¹⁵. They continue here because
	they are found from the factors of the Gramians. They change by less than 1% if the
	states are given a random rotation, until they reach about 10⁻²⁶. The flat part at
	the end is rounding error.
	*/

	fmt.Printf("Largest magnitude of the eigenvalues of A: %.4f\n", spectralRadius(sysFull.a))
	sysBT, hsvs := balancedModel(sysFull, Lc, Lo, r) // Balanced truncation
	energy := floats.CumSum(make([]float64, len(hsvs)), hsvs)
	floats.Scale(1/energy[len(energy)-1], energy)
	fmt.Printf("Fraction of the sum of the Hankel singular values in the first %d: %.3f\n", r, energy[r-1])

	order := make([]float64, len(hsvs))
	for i := range order {
		order[i] = float64(i + 1)
	}
	left, right := plot.New(), plot.New()
	left.Y.Label.Text = "Hankel singular value"
	left.Y.Scale = plot.LogScale{}
	left.Y.Tick.Marker = decades{}
	right.Y.Label.Text = "Cumulative fraction"
	for _, h := range []struct {
		p *plot.Plot
		y []float64
	}{{left, hsvs}, {right, energy}} {
		h.p.X.Label.Text = "r"
		mark, err := plotter.NewScatter(plotter.XYs{{X: r, Y: h.y[r-1]}})
		if err != nil {
			log.Fatal(err)
		}
		mark.GlyphStyle = draw.GlyphStyle{Color: color.RGBA{R: 255, A: 255}, Radius: 4, Shape: draw.RingGlyph{}}
		h.p.Add(plotter.NewGrid(), line(order, h.y, color.Black, 1.5), mark)
	}
	right.Y.Min = 0
	img := vgimg.New(24*vg.Centimeter, 10*vg.Centimeter)
	drawAligned(draw.New(img), [][]*plot.Plot{{left, right}})
	show.PNG(img.Image(), "", "")

	// Compute BPOD

	/*{md}
	Balanced POD uses the states during the impulse responses of the system and its
	adjoint in place of the factors of the Gramians. The rest of the calculation is the
	same. The Python code finds the product of the two matrices a block at a time to show
	its structure, but it is a single matrix multiplication.
	*/

	const snapshots = 5*r + 1
	Xdata := impulseStates(sysFull.a, sysFull.b, snapshots)
	Ydata := impulseStates(sysFull.a.T(), sysFull.c.T(), snapshots)
	sysBPOD, _ := balancedModel(sysFull, Xdata, Ydata, r)

	/*{md}
	## Plot impulse responses for all methods

	The Python code draws all the responses on one plot, and in its saved output the
	response of the balanced truncation grows to 10²³. Its library treats some of the
	states of this stable system as unstable. The plots here have the layout of
	Figure 9.4 in the book, with one for each pair of an input and an output.
	*/

	const steps = 61
	full := sysFull.impulse(steps)
	bt := sysBT.impulse(steps)
	bpod := sysBPOD.impulse(steps)
	fmt.Printf("Relative error of balanced truncation: %.4f\n", relativeError(bt, full))
	fmt.Printf("Relative error of balanced POD: %.4f\n", relativeError(bpod, full))
	show.PNG(plotResponses([]response{
		{"Full model, n=100", full, mplColors[0], 2},
		{fmt.Sprintf("Balanced truncation, r=%d", r), bt, mplColors[1], 1.2},
		{fmt.Sprintf("Balanced POD, r=%d", r), bpod, mplColors[2], 0.8},
	}), "", "")
}

/*{md}
The code below is helper code only.
*/

// system is the discrete-time linear system
//
//	x[k+1] = ax[k] + bu[k]
//	y[k] = cx[k] + du[k]
type system struct {
	a, b, c, d mat.Matrix
}

// impulse returns the response of the system at each step to a unit impulse at step
// zero. Element i, j of each matrix is the response of output i to input j.
func (s system) impulse(steps int) []*mat.Dense {
	y := make([]*mat.Dense, steps)
	y[0] = mat.DenseCopyOf(s.d)
	x := mat.DenseCopyOf(s.b)
	for k := 1; k < steps; k++ {
		y[k] = new(mat.Dense)
		y[k].Mul(s.c, x)
		var next mat.Dense
		next.Mul(s.a, x)
		x = &next
	}
	return y
}

// readDoubles returns the named matrix of double precision values in the MAT-file
// at path.
func readDoubles(path, name string) *mat.Dense {
	const miDOUBLE = 9
	rows, cols, data := readMAT(path, name, miDOUBLE)
	x := mat.NewDense(rows, cols, nil)
	x.Apply(func(i, j int, _ float64) float64 {
		return math.Float64frombits(binary.LittleEndian.Uint64(data[8*(j*rows+i):]))
	}, x)
	return x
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

// gramianFactor returns an l for which l*lᵀ is the controllability Gramian of a stable
// discrete-time system
//
//	w = bbᵀ + abbᵀaᵀ + a²bbᵀ(a²)ᵀ + ...
//
// Each iteration doubles the number of terms, and then uses an LQ factorization to
// reduce l to a square matrix. The observability factor is found by passing aᵀ and cᵀ.
//
// Working with the factor and not with w keeps small singular values that would be
// lost to rounding error in w.
func gramianFactor(a, b mat.Matrix) *mat.Dense {
	const (
		tol     = 1e-16
		maxIter = 50
	)
	n, m := b.Dims()
	l := mat.NewDense(n, max(n, m), nil)
	l.Slice(0, n, 0, m).(*mat.Dense).Copy(b)
	power := mat.DenseCopyOf(a)
	for range maxIter {
		var next, terms, square mat.Dense
		next.Mul(power, l)
		if mat.Norm(&next, 2) <= tol*mat.Norm(l, 2) {
			return l
		}
		terms.Augment(l, &next)
		var lq mat.LQ
		lq.Factorize(&terms)
		var lower mat.Dense
		lq.LTo(&lower)
		l = mat.DenseCopyOf(lower.Slice(0, n, 0, n))

		square.Mul(power, power)
		power = &square
	}
	log.Fatalf("no convergence after %d iterations", maxIter)
	return nil
}

// spectralRadius returns the largest magnitude of the eigenvalues of a.
func spectralRadius(a mat.Matrix) float64 {
	var eig mat.Eigen
	ok := eig.Factorize(a, mat.EigenNone)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	var radius float64
	for _, v := range eig.Values(nil) {
		radius = max(radius, cmplx.Abs(v))
	}
	return radius
}

// balancedModel returns a model of s with r states, and the singular values of loᵀ*lc.
// The matrices lc*lcᵀ and lo*loᵀ are the controllability and observability Gramians of
// s, or approximations to them.
func balancedModel(s system, lc, lo *mat.Dense, r int) (model system, sigma []float64) {
	var h mat.Dense
	h.Mul(lo.T(), lc)
	var svd mat.SVD
	ok := svd.Factorize(&h, mat.SVDThin)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	sigma = svd.Values(nil)
	var u, v mat.Dense
	svd.UTo(&u)
	svd.VTo(&v)

	// The columns of phi are the direct modes and those of psi are the adjoint modes.
	scale := mat.NewDiagDense(r, nil)
	for i, s := range sigma[:r] {
		scale.SetDiag(i, 1/math.Sqrt(s))
	}
	rows, _ := u.Dims()
	cols, _ := v.Dims()
	var phi, psi mat.Dense
	phi.Product(lc, v.Slice(0, cols, 0, r), scale)
	psi.Product(lo, u.Slice(0, rows, 0, r), scale)

	var ar, br, cr mat.Dense
	ar.Product(psi.T(), s.a, &phi)
	br.Mul(psi.T(), s.b)
	cr.Mul(s.c, &phi)
	return system{a: &ar, b: &br, c: &cr, d: s.d}, sigma
}

// decades is a plot.Ticker that labels every fifth power of ten.
type decades struct{}

func (decades) Ticks(min, max float64) []plot.Tick {
	var ticks []plot.Tick
	for e := math.Ceil(math.Log10(min)); e <= math.Log10(max); e++ {
		t := plot.Tick{Value: math.Pow(10, e)}
		if math.Mod(e, 5) == 0 {
			t.Label = fmt.Sprintf("1e%g", e)
		}
		ticks = append(ticks, t)
	}
	return ticks
}

// impulseStates returns the matrix [b ab a²b ...] with the given number of blocks.
func impulseStates(a, b mat.Matrix, blocks int) *mat.Dense {
	n, q := b.Dims()
	x := mat.NewDense(n, q*blocks, nil)
	x.Slice(0, n, 0, q).(*mat.Dense).Copy(b)
	for i := 1; i < blocks; i++ {
		x.Slice(0, n, q*i, q*(i+1)).(*mat.Dense).Mul(a, x.Slice(0, n, q*(i-1), q*i))
	}
	return x
}

// relativeError returns the size of the difference between got and want relative to
// the size of want, over all steps, inputs and outputs.
func relativeError(got, want []*mat.Dense) float64 {
	var num, den float64
	for k, w := range want {
		var diff mat.Dense
		diff.Sub(got[k], w)
		num = math.Hypot(num, mat.Norm(&diff, 2))
		den = math.Hypot(den, mat.Norm(w, 2))
	}
	return num / den
}

// response is an impulse response with the name and style used to plot it.
type response struct {
	name  string
	y     []*mat.Dense
	col   color.Color
	width vg.Length
}

// plotResponses returns an image with a plot for each pair of an output and an input
// of the responses.
func plotResponses(responses []response) image.Image {
	p, q := responses[0].y[0].Dims()
	plots := make([][]*plot.Plot, p)
	for i := range plots {
		plots[i] = make([]*plot.Plot, q)
		for j := range plots[i] {
			pl := plot.New()
			if i == 0 {
				pl.Title.Text = fmt.Sprintf("u%d", j+1)
			}
			if i == p-1 {
				pl.X.Label.Text = "t"
			}
			if j == 0 {
				pl.Y.Label.Text = fmt.Sprintf("y%d", i+1)
			}
			pl.Legend.Top = true
			for _, r := range responses {
				y := make([]float64, len(r.y))
				for k, m := range r.y {
					y[k] = m.At(i, j)
				}
				l := stepLine(0, y, r.col, r.width)
				pl.Add(l)
				if i == p-1 && j == q-1 {
					pl.Legend.Add(r.name, l)
				}
			}
			plots[i][j] = pl
		}
	}
	img := vgimg.New(24*vg.Centimeter, 20*vg.Centimeter)
	drawAligned(draw.New(img), plots)
	return img.Image()
}

// stepLine returns a line through the values in y at integer times from start, with each
// value held until the next.
func stepLine(start int, y []float64, col color.Color, width vg.Length) *plotter.Line {
	t := make([]float64, len(y))
	for i := range t {
		t[i] = float64(start + i)
	}
	l := line(t, y, col, width)
	l.StepStyle = plotter.PostStep
	return l
}

func line(x, y []float64, col color.Color, width vg.Length) *plotter.Line {
	l, err := plotter.NewLine(slicesToXYs(x, y))
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
	l.LineStyle.Width = width
	return l
}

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

// drawAligned draws the rows of plots to dc with their axes aligned.
func drawAligned(dc draw.Canvas, plots [][]*plot.Plot) {
	tiles := draw.Tiles{
		Rows: len(plots), Cols: len(plots[0]),
		PadX: 5 * vg.Millimeter, PadY: 5 * vg.Millimeter,
	}
	for i, row := range plot.Align(plots, tiles, dc) {
		for j, c := range row {
			plots[i][j].Draw(c)
		}
	}
}

// mplColors holds the first of Matplotlib's default colors.
var mplColors = []color.Color{
	color.RGBA{R: 31, G: 119, B: 180, A: 255},
	color.RGBA{R: 255, G: 127, B: 14, A: 255},
	color.RGBA{R: 44, G: 160, B: 44, A: 255},
}

//go:generate bash -c "rm -f CH09_SEC03_ERA_OKID*.png"
//go:generate gd -o CH09_SEC03_ERA_OKID.md CH09_SEC03_ERA_OKID.go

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
	"math/rand"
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
	path := filepath.FromSlash("../DATA/testSys_ABCD.mat")
	sysFull := system{
		a: readDoubles(path, "A"),
		b: readDoubles(path, "B"),
		c: readDoubles(path, "C"),
		d: readDoubles(path, "D"),
	}
	const (
		q = 2  // Number of inputs
		r = 10 // Reduced model order
	)

	/*{md}
	Gonum does not provide functions for system identification. The `era` and `okid`
	functions are in the helper code below.
	*/

	// Compute ERA from impulse response
	YY := sysFull.impulse(5*r + 2)
	mco := (len(YY) - 1) / 2 // m_c = m_o = (m-1)/2
	sysERA := era(YY, mco, mco, r)

	// Compute random input simulation for OKID
	rnd := rand.New(rand.NewSource(1))
	uRandom := mat.NewDense(q, 200, nil) // Random forcing input
	uRandom.Apply(func(_, _ int, _ float64) float64 { return rnd.NormFloat64() }, uRandom)
	yRandom := sysFull.lsim(uRandom) // Output

	// Compute OKID and then ERA
	H := okid(yRandom, uRandom, 5*r)
	mco = (len(H) - 1) / 2 // m_c = m_o
	sysERAOKID := era(H, mco, mco, r)

	/*{md}
	## Plot impulse responses for all methods

	The ERA/OKID model is much closer to the full model than it is in the Python plots.
	The Python code leaves out the term for i=k-1 of the sum in equation 9.55 of the
	book, because the end of its `range` is one too small, so its impulse response is
	wrong from the third step. The MATLAB code in the book has all the terms.

	Each value is held until the next step. The Python code draws the steps the other
	way, so its plots are one step to the left of these.
	*/

	const steps = 61
	full := sysFull.impulse(steps)
	yERA := sysERA.impulse(steps)
	yERAOKID := sysERAOKID.impulse(steps)
	fmt.Printf("Relative error of impulse response from OKID: %.4f\n", relativeError(H, full[:len(H)]))
	fmt.Printf("Relative error of ERA model: %.4f\n", relativeError(yERA, full))
	fmt.Printf("Relative error of ERA/OKID model: %.4f\n", relativeError(yERAOKID, full))
	show.PNG(plotResponses([]response{
		{"Full model, n=100", full, mplColors[0], 2},
		{fmt.Sprintf("ERA, r=%d", r), yERA, mplColors[1], 1.2},
		{fmt.Sprintf("ERA/OKID, r=%d", r), yERAOKID, mplColors[2], 0.8},
	}), "", "")

	/*{md}
	## Plot input/output pair for OKID

	The Python code plots the inputs a second time in place of the outputs.
	*/

	var plots [][]*plot.Plot
	for _, s := range []struct {
		title, name string
		x           *mat.Dense
	}{
		{"Inputs", "u", uRandom},
		{"Outputs", "y", yRandom},
	} {
		p := plot.New()
		p.Title.Text = s.title
		p.X.Label.Text = "t"
		p.Y.Label.Text = s.name
		p.Legend.Top = true
		rows, _ := s.x.Dims()
		for i := range rows {
			l := stepLine(0, s.x.RawRowView(i), mplColors[i], 1)
			p.Add(l)
			p.Legend.Add(fmt.Sprintf("%s%d", s.name, i+1), l)
		}
		plots = append(plots, []*plot.Plot{p})
	}
	img := vgimg.New(20*vg.Centimeter, 18*vg.Centimeter)
	drawAligned(draw.New(img), plots)
	show.PNG(img.Image(), "", "")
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

// lsim returns the output of the system, with a column for each column of the input,
// u. The state starts at zero.
func (s system) lsim(u *mat.Dense) *mat.Dense {
	n, _ := s.a.Dims()
	p, _ := s.c.Dims()
	_, steps := u.Dims()
	y := mat.NewDense(p, steps, nil)
	x := mat.NewVecDense(n, nil)
	for k := range steps {
		var cx, du, ax, bu mat.VecDense
		cx.MulVec(s.c, x)
		du.MulVec(s.d, u.ColView(k))
		cx.AddVec(&cx, &du)
		y.SetCol(k, cx.RawVector().Data)

		ax.MulVec(s.a, x)
		bu.MulVec(s.b, u.ColView(k))
		x.AddVec(&ax, &bu)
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

// era returns a model with r states for a system with the impulse response in y, using
// the eigensystem realization algorithm. The Hankel matrix has m×n blocks, and y must
// have more than m+n steps.
func era(y []*mat.Dense, m, n, r int) system {
	if len(y) <= m+n {
		log.Fatalf("not enough steps in impulse response: %d <= %d", len(y), m+n)
	}
	nout, nin := y[0].Dims()
	h := mat.NewDense(nout*m, nin*n, nil)
	h2 := mat.NewDense(nout*m, nin*n, nil)
	for i := range m {
		for j := range n {
			// The first step is d, and is not part of the matrix.
			block := func(m *mat.Dense) *mat.Dense {
				return m.Slice(nout*i, nout*(i+1), nin*j, nin*(j+1)).(*mat.Dense)
			}
			block(h).Copy(y[i+j+1])
			block(h2).Copy(y[i+j+2])
		}
	}

	var svd mat.SVD
	ok := svd.Factorize(h, mat.SVDThin)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	var u, v mat.Dense
	svd.UTo(&u)
	svd.VTo(&v)
	scale := mat.NewDiagDense(r, nil) // The square root of the inverse of Sigma.
	for i, s := range svd.Values(nil)[:r] {
		scale.SetDiag(i, 1/math.Sqrt(s))
	}
	var left, right mat.Dense
	left.Mul(scale, u.Slice(0, nout*m, 0, r).T())
	right.Mul(v.Slice(0, nin*n, 0, r), scale)

	var ar, br, cr mat.Dense
	ar.Product(&left, h2, &right)
	br.Mul(&left, h.Slice(0, nout*m, 0, nin))
	cr.Mul(h.Slice(0, nout, 0, nin*n), &right)
	return system{a: &ar, b: &br, c: &cr, d: y[0]}
}

// okid returns the first l+1 steps of the impulse response of a system that has output
// y for the input u, using observer Kalman filter identification. The rows of y and u
// are the outputs and inputs and their columns are the time steps.
func okid(y, u *mat.Dense, l int) []*mat.Dense {
	const rcond = 1e-3 // Singular values smaller than this are ignored, relative to the largest.

	p, m := y.Dims()
	q, _ := u.Dims()

	// Form the data matrix, with the inputs above delayed copies of the inputs
	// and outputs.
	var w mat.Dense
	w.Stack(u, y)
	v := mat.NewDense(q+(q+p)*l, m, nil)
	v.Slice(0, q, 0, m).(*mat.Dense).Copy(u)
	for i := 1; i <= l; i++ {
		v.Slice(q+(q+p)*(i-1), q+(q+p)*i, i, m).(*mat.Dense).Copy(w.Slice(0, q+p, 0, m-i))
	}

	// Solve ybar*v = y for the observer Markov parameters.
	var svd mat.SVD
	ok := svd.Factorize(v.T(), mat.SVDThin)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	var ybarT mat.Dense
	svd.SolveTo(&ybarT, y.T(), svd.Rank(rcond))

	// Isolate the system Markov parameters.
	columns := func(from, n int) *mat.Dense {
		var c mat.Dense
		c.CloneFrom(ybarT.Slice(from, from+n, 0, p).T())
		return &c
	}
	h := make([]*mat.Dense, l+1)
	h[0] = columns(0, q) // The feed-through term, d.
	observer := make([]*mat.Dense, l+1)
	for k := 1; k <= l; k++ {
		at := q + (q+p)*(k-1)
		h[k] = columns(at, q)
		observer[k] = columns(at+q, p)
		for i := 1; i <= k; i++ {
			var term mat.Dense
			term.Mul(observer[i], h[k-i])
			h[k].Add(h[k], &term)
		}
	}
	return h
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

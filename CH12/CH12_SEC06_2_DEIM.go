//go:generate bash -c "rm -f CH12_SEC06_2_DEIM_[0-9]*.png"
//go:generate gd -o CH12_SEC06_2_DEIM.md CH12_SEC06_2_DEIM.go

package main

import (
	"image/color"
	"log"
	"math"
	"math/cmplx"
	"slices"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/cmplxs"
	"gonum.org/v1/gonum/dsp/fourier"
	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	// spatial discretization
	const (
		l = 40.0
		n = 256
	)
	x := floats.Span(make([]float64, n), -l/2, l/2-l/n)
	fft := fourier.NewCmplxFFT(n)
	k := wavenumbers(fft, l)
	t := floats.Span(make([]float64, 61), 0, 2*math.Pi) // time domain collection points

	/*{md}
	Gonum does not provide an ODE solver, so the `odeint` function in the helper
	code below stands in for SciPy's. It works with complex values, so there is no
	need to separate the real and imaginary parts as the Python code does.
	*/

	u := make([]complex128, n)
	nlsRHS := func(dst, ut []complex128) {
		fft.Sequence(u, ut)
		cmplxs.Scale(1.0/n, u)
		cube(u)
		fft.Coefficients(dst, u)
		for i, k := range k {
			dst[i] = -0.5i*k*k*ut[i] + 1i*dst[i]
		}
	}
	u0 := make([]complex128, n)
	for i, x := range x {
		u0[i] = complex(2/math.Cosh(x), 0)
	}
	usol := odeint(nlsRHS, fft.Coefficients(nil, u0), t, 1e-8)
	for _, u := range usol {
		fft.Sequence(u, u) // transforming back
		cmplxs.Scale(1.0/n, u)
	}

	/*{md}
	Gonum does not provide 3D plots, so the axes are drawn by a plotter in the helper
	code below, and the lines are projected onto the plane of the plot. There is no
	perspective, unlike in Matplotlib's 3D plots.
	*/

	img := vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	waterfall(x, t, magnitudes(usol)).Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	/*{md}
	Gonum's matrix decompositions and solvers only accept real matrices, but the
	solution is complex. A complex matrix A+iB can be represented by the real matrix

	    A -B
	    B  A

	Sums, products and inverses of these represent those of the complex matrices, and the
	transpose represents the conjugate transpose. The singular values are also the same,
	with each repeated. The `realForm` function in the helper code below makes these
	matrices, and `complexForm` does the reverse.
	*/

	const r = 3             // select rank truncation
	psi := leftSVD(usol, r) // select POD modes

	// The nonlinear term
	nl := make([][]complex128, len(usol))
	for i, u := range usol {
		nl[i] = cube(slices.Clone(u))
		cmplxs.Scale(1i, nl[i])
	}
	xi := leftSVD(nl, r)
	points := deimPoints(xi)

	/*{md}
	The Python code projects onto the modes with their transpose, where the
	conjugate transpose is correct and is used here. The modes are nearly real, so the
	magnitudes found below are similar, but the phases differ.
	*/

	a0 := make([]complex128, r) // project initial conditions
	for j, psi := range psi {
		a0[j] = cmplxs.Dot(psi, u0) // This uses the conjugate of psi.
	}

	psiT := realForm(psi).T()
	var inv, prod mat.Dense
	err := inv.Inverse(realForm(elements(xi, points)))
	if err != nil {
		log.Fatal(err)
	}
	prod.Product(psiT, realForm(xi), &inv)
	pNL := complexForm(&prod)                // nonlinear projection
	pPsi := transpose(elements(psi, points)) // interpolation of psi

	lxx := make([][]complex128, r)
	for j, psi := range psi {
		c := fft.Coefficients(nil, psi)
		for i, k := range k {
			c[i] *= -k * k / n
		}
		lxx[j] = fft.Sequence(nil, c)
	}
	prod.Reset()
	prod.Mul(psiT, realForm(lxx))
	linear := complexForm(&prod) // projected linear term

	v := make([]complex128, r)
	la := make([]complex128, r)
	romRHS := func(dst, a []complex128) {
		cube(mulVec(v, pPsi, a))
		mulVec(dst, pNL, v)
		mulVec(la, linear, a)
		for i := range dst {
			dst[i] = 0.5i*la[i] + 1i*dst[i]
		}
	}
	xTilde := make([][]complex128, len(t)) // DEIM approximation
	for i, a := range odeint(romRHS, a0, t, 1e-8) {
		xTilde[i] = make([]complex128, n)
		for j, psi := range psi {
			cmplxs.AddScaled(xTilde[i], a[j], psi)
		}
	}

	/*{md}
	The magnitudes from the reduced model, which has only three variables, are close to
	those of the solution above. The phase is not as good, and drifts with time.
	*/

	img = vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	waterfall(x, t, magnitudes(xTilde)).Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	/*{md}
	These are the real parts of the POD modes, and the DEIM points. The signs of the modes
	are arbitrary. The solution is symmetric, so a point and its mirror image are equally
	good. Which is chosen depends on rounding errors, and may differ from the Python code.
	*/

	img = vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	pointsPlot("", x, psi, points).Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	/*{md}
	QR compare

	The points can also be found from the pivots of a QR decomposition. Gonum's
	`lapack64.Geqp3` function does this, but only for real matrices. Only the first three
	pivots are needed here, so the `qrPivots` function in the helper code below finds them
	directly.
	*/

	img = vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	drawTiles(draw.New(img), 1,
		pointsPlot("DEIM", x, psi, points),
		pointsPlot("QR", x, psi, qrPivots(nl, r)),
	)
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// wavenumbers returns the discrete wavenumbers for the coefficients of fft over
// a domain of length l.
func wavenumbers(fft *fourier.CmplxFFT, l float64) []complex128 {
	n := fft.Len()
	kappa := make([]complex128, n)
	for i := range kappa {
		kappa[i] = complex(2*math.Pi*fft.Freq(i)*float64(n)/l, 0)
	}
	return kappa
}

// odeint returns the solution to dy/dt = rhs(y) at each of the times in t,
// starting from y0 at t[0]. The rhs function must write the derivative of y
// into dst and must not modify y. Steps are taken using the Dormand-Prince
// 5(4) method with the step size chosen to keep the estimated error of each
// element of y within tol, relative to the greater of one and its magnitude.
func odeint(rhs func(dst, y []complex128), y0 []complex128, t []float64, tol float64) [][]complex128 {
	k := make([][]complex128, len(dormandPrince))
	for i := range k {
		k[i] = make([]complex128, len(y0))
	}
	y := append([]complex128(nil), y0...)
	next := make([]complex128, len(y0))
	errs := make([]complex128, len(y0))

	sol := [][]complex128{append([]complex128(nil), y0...)}
	h := (t[1] - t[0]) / 100
	for i, end := range t[1:] {
		for now := t[i]; now < end; {
			// Do not step past the requested time.
			step := math.Min(h, end-now)
			if now+step == now {
				log.Fatalf("step size too small at t=%v", now)
			}

			// The final stage is evaluated at the fifth order solution
			// so next holds that solution at the end of the loop.
			for s, row := range dormandPrince {
				copy(next, y)
				for j, a := range row {
					cmplxs.AddScaled(next, complex(step*a, 0), k[j])
				}
				rhs(k[s], next)
			}
			for j := range errs {
				errs[j] = 0
			}
			for s, e := range dormandPrinceErr {
				cmplxs.AddScaled(errs, complex(step*e, 0), k[s])
			}

			var worst float64
			for j, e := range errs {
				scale := tol * math.Max(1, cmplx.Abs(y[j]))
				worst = math.Max(worst, cmplx.Abs(e)/scale)
			}
			if math.IsNaN(worst) {
				log.Fatalf("solution diverged at t=%v", now)
			}
			if worst <= 1 {
				y, next = next, y
				if step == end-now {
					now = end
				} else {
					now += step
				}
			}
			if worst > 1 || step == h {
				h = step * math.Min(5, math.Max(0.2, 0.9*math.Pow(worst, -0.2)))
			}
		}
		sol = append(sol, append([]complex128(nil), y...))
	}
	return sol
}

// dormandPrince holds the stage coefficients of the Dormand-Prince method.
var dormandPrince = [][]float64{
	{},
	{1.0 / 5},
	{3.0 / 40, 9.0 / 40},
	{44.0 / 45, -56.0 / 15, 32.0 / 9},
	{19372.0 / 6561, -25360.0 / 2187, 64448.0 / 6561, -212.0 / 729},
	{9017.0 / 3168, -355.0 / 33, 46732.0 / 5247, 49.0 / 176, -5103.0 / 18656},
	{35.0 / 384, 0, 500.0 / 1113, 125.0 / 192, -2187.0 / 6784, 11.0 / 84},
}

// dormandPrinceErr holds the differences between the weights of the fifth and
// fourth order solutions.
var dormandPrinceErr = []float64{
	71.0 / 57600, 0, -71.0 / 16695, 71.0 / 1920, -17253.0 / 339200, 22.0 / 525, -1.0 / 40,
}

// cube multiplies each element of u by its squared magnitude, and returns u.
func cube(u []complex128) []complex128 {
	for i, v := range u {
		abs := cmplx.Abs(v)
		u[i] *= complex(abs*abs, 0)
	}
	return u
}

// waterfall returns a plot of the rows of z, which has a row for each time and a
// column for each x, as lines in three dimensions.
func waterfall(x, t []float64, z *mat.Dense) *plot.Plot {
	v := view{
		min:  [3]float64{x[0], t[0], 0},
		max:  [3]float64{x[len(x)-1], t[len(t)-1], mat.Max(z)},
		azim: 110, elev: 25,
	}
	p := plot.New()
	p.HideAxes()
	p.Add(frame{v})
	for i, t := range t {
		xy := make(plotter.XYs, len(x))
		for j, x := range x {
			xy[j] = v.at([3]float64{x, t, z.At(i, j)})
		}
		p.Add(line(xy, color.Black, 0.75))
	}
	return p
}

// view is a projection onto the plane of a plot of the box with corners min and
// max. The box is drawn as a cube with sides of length one centered on the
// origin, seen from a great distance. The azimuth and elevation of the viewer
// are in degrees and are measured as they are by Matplotlib.
type view struct {
	min, max   [3]float64
	azim, elev float64
}

// project returns the position of pt in the plane of the plot, and its distance
// from the center of the box towards the viewer.
func (v view) project(pt [3]float64) (at plotter.XY, near float64) {
	for i := range pt {
		pt[i] = (pt[i]-v.min[i])/(v.max[i]-v.min[i]) - 0.5
	}
	sinA, cosA := math.Sincos(v.azim * math.Pi / 180)
	sinE, cosE := math.Sincos(v.elev * math.Pi / 180)
	out := pt[0]*cosA + pt[1]*sinA
	at.X = pt[1]*cosA - pt[0]*sinA
	at.Y = pt[2]*cosE - out*sinE
	return at, out*cosE + pt[2]*sinE
}

// at returns the position of pt in the plane of the plot.
func (v view) at(pt [3]float64) plotter.XY {
	xy, _ := v.project(pt)
	return xy
}

// frame is a plotter that draws the axes of a view, with grid lines on the three
// sides of the box that are farthest from the viewer.
type frame struct {
	view
}

var (
	_ plot.Plotter    = frame{}
	_ plot.DataRanger = frame{}
)

func (f frame) Plot(c draw.Canvas, p *plot.Plot) {
	trX, trY := p.Transforms(&c)
	point := func(pt [3]float64) vg.Point {
		at, _ := f.project(pt)
		return vg.Point{X: trX(at.X), Y: trY(at.Y)}
	}

	// Find the sides that are nearest to and farthest from the viewer.
	near, far := f.max, f.min
	for i := range near {
		pt := f.min
		_, low := f.project(pt)
		pt[i] = f.max[i]
		_, high := f.project(pt)
		if high < low {
			near[i], far[i] = far[i], near[i]
		}
	}

	grid := draw.LineStyle{Color: color.Gray{Y: 200}, Width: vg.Points(0.5)}
	edge := draw.LineStyle{Color: color.Black, Width: vg.Points(0.5)}
	for i := range f.min {
		// Label the edges at the bottom of the box nearest to the viewer,
		// and the vertical edge on the right.
		label := near
		label[2] = f.min[2]
		if i == 2 {
			label = near
			label[0] = far[0]
			other := near
			other[1] = far[1]
			if point(other).X > point(label).X {
				label = other
			}
		}
		from, to := label, label
		from[i], to[i] = f.min[i], f.max[i]

		// Draw grid lines at the ticks and at the edges of the sides.
		lines := []plot.Tick{{Value: f.min[i]}, {Value: f.max[i]}}
		for _, t := range (plot.DefaultTicks{}).Ticks(f.min[i], f.max[i]) {
			if !t.IsMinor() && f.min[i] <= t.Value && t.Value <= f.max[i] {
				lines = append(lines, t)
			}
		}
		for _, t := range lines {
			for j := range f.min {
				if j == i {
					continue
				}
				from, to := far, far
				from[i], to[i] = t.Value, t.Value
				from[j], to[j] = f.min[j], f.max[j]
				c.StrokeLine2(grid, point(from).X, point(from).Y, point(to).X, point(to).Y)
			}

			// Put the label outside the box.
			label[i] = t.Value
			at := point(label)
			style := p.X.Tick.Label
			if i == 2 {
				style.XAlign, style.YAlign = draw.XLeft, draw.YCenter
				at.X += vg.Points(5)
			} else {
				inside := label
				inside[1-i] = far[1-i]
				style.XAlign, style.YAlign = draw.XRight, draw.YTop
				gap := vg.Points(-4)
				if at.X > point(inside).X {
					style.XAlign = draw.XLeft
					gap = -gap
				}
				at.X += gap
				at.Y -= vg.Points(3)
			}
			c.FillText(style, at, t.Label)
		}
		c.StrokeLine2(edge, point(from).X, point(from).Y, point(to).X, point(to).Y)
	}
}

// DataRange returns a range that has room for the box and its labels.
func (f frame) DataRange() (xmin, xmax, ymin, ymax float64) {
	return -0.9, 0.9, -0.9, 0.9
}

func line(xy plotter.XYs, col color.Color, width vg.Length) *plotter.Line {
	l, err := plotter.NewLine(xy)
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
	l.LineStyle.Width = width
	return l
}

func magnitudes(z [][]complex128) *mat.Dense {
	abs := mat.NewDense(len(z), len(z[0]), nil)
	abs.Apply(func(i, j int, _ float64) float64 { return cmplx.Abs(z[i][j]) }, abs)
	return abs
}

// leftSVD returns the first r left singular vectors of the matrix with the given
// columns. Their singular values must be distinct. The phase of each vector is
// chosen to make its real part as large as possible.
func leftSVD(cols [][]complex128, r int) [][]complex128 {
	n := len(cols[0])
	var svd mat.SVD
	ok := svd.Factorize(realForm(cols), mat.SVDThinU)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	var vecs mat.Dense
	svd.UTo(&vecs)

	u := make([][]complex128, r)
	for j := range u {
		// Each singular value is repeated, so use every second vector.
		v := make([]complex128, n)
		var sum complex128
		for i := range v {
			v[i] = complex(vecs.At(i, 2*j), vecs.At(i+n, 2*j))
			sum += v[i] * v[i]
		}
		cmplxs.Scale(cmplx.Rect(1, -cmplx.Phase(sum)/2), v)
		u[j] = v
	}
	return u
}

// realForm returns the real matrix that represents the complex matrix with the
// given columns.
func realForm(cols [][]complex128) *mat.Dense {
	n, m := len(cols[0]), len(cols)
	a := mat.NewDense(2*n, 2*m, nil)
	for j, col := range cols {
		for i, v := range col {
			a.Set(i, j, real(v))
			a.Set(i, j+m, -imag(v))
			a.Set(i+n, j, imag(v))
			a.Set(i+n, j+m, real(v))
		}
	}
	return a
}

// complexForm returns the rows of the complex matrix represented by a.
func complexForm(a *mat.Dense) [][]complex128 {
	r, c := a.Dims()
	r, c = r/2, c/2
	rows := make([][]complex128, r)
	for i := range rows {
		rows[i] = make([]complex128, c)
		for j := range rows[i] {
			rows[i][j] = complex(a.At(i, j), a.At(i+r, j))
		}
	}
	return rows
}

// deimPoints returns the interpolation points for the given modes. The first is
// where the first mode is largest. Each of the others is where the error is largest
// when the next mode is interpolated from the earlier modes and points.
func deimPoints(modes [][]complex128) []int {
	points := []int{largest(modes[0])}
	for j := 1; j < len(modes); j++ {
		earlier, next := modes[:j], modes[j:j+1]
		var c mat.Dense
		err := c.Solve(realForm(elements(earlier, points)), realForm(elements(next, points)))
		if err != nil {
			log.Fatal(err)
		}
		res := slices.Clone(modes[j])
		for i, m := range earlier {
			cmplxs.AddScaled(res, -complex(c.At(i, 0), c.At(i+j, 0)), m)
		}
		points = append(points, largest(res))
	}
	return points
}

// largest returns the index of the element of v with the greatest magnitude.
func largest(v []complex128) int {
	var at int
	for i := range v {
		if cmplx.Abs(v[i]) > cmplx.Abs(v[at]) {
			at = i
		}
	}
	return at
}

// elements returns the elements of each column at the given indices.
func elements(cols [][]complex128, at []int) [][]complex128 {
	dst := make([][]complex128, len(cols))
	for j, col := range cols {
		for _, i := range at {
			dst[j] = append(dst[j], col[i])
		}
	}
	return dst
}

// transpose returns the transpose, without conjugation, of a.
func transpose(a [][]complex128) [][]complex128 {
	dst := make([][]complex128, len(a[0]))
	for _, row := range a {
		for j, v := range row {
			dst[j] = append(dst[j], v)
		}
	}
	return dst
}

// mulVec sets dst to the product of the matrix with the given rows and x, and
// returns dst.
func mulVec(dst []complex128, rows [][]complex128, x []complex128) []complex128 {
	for i, row := range rows {
		dst[i] = 0
		for j, v := range row {
			dst[i] += v * x[j]
		}
	}
	return dst
}

// qrPivots returns the first n pivots of the QR decomposition with column pivoting
// of the matrix with the given rows.
func qrPivots(rows [][]complex128, n int) []int {
	cols := transpose(rows)
	var pivots []int
	for range n {
		var at int
		for j := range cols {
			if cmplxs.Norm(cols[j], 2) > cmplxs.Norm(cols[at], 2) {
				at = j
			}
		}
		pivots = append(pivots, at)

		// Remove the part of every column in the direction of the pivot.
		q := slices.Clone(cols[at])
		cmplxs.Scale(complex(1/cmplxs.Norm(q, 2), 0), q)
		for _, col := range cols {
			cmplxs.AddScaled(col, -cmplxs.Dot(q, col), q)
		}
	}
	return pivots
}

// pointsPlot returns a plot of the real parts of the modes near the center, with
// vertical lines at the given points.
func pointsPlot(title string, x []float64, modes [][]complex128, points []int) *plot.Plot {
	p := plot.New()
	p.Title.Text = title
	for j, m := range modes {
		p.Add(line(slicesToXYs(x, realOf(m)), mplColors[j], 2))
	}
	p.Add(markers(x, points, -1, 1, color.Black)...)
	p.X.Min, p.X.Max = -4, 4
	p.Y.Min, p.Y.Max = -1, 1
	return p
}

// mplColors holds the first of Matplotlib's default colors.
var mplColors = []color.Color{
	color.RGBA{R: 31, G: 119, B: 180, A: 255},
	color.RGBA{R: 255, G: 127, B: 14, A: 255},
	color.RGBA{R: 44, G: 160, B: 44, A: 255},
}

// markers returns vertical lines between lo and hi at the given indices of x.
func markers(x []float64, at []int, lo, hi float64, col color.Color) []plot.Plotter {
	var lines []plot.Plotter
	for _, i := range at {
		lines = append(lines, line(plotter.XYs{{X: x[i], Y: lo}, {X: x[i], Y: hi}}, col, 1.5))
	}
	return lines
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

func realOf(z []complex128) []float64 {
	return cmplxs.Real(make([]float64, len(z)), z)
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

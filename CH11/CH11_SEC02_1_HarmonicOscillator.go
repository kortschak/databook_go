//go:generate bash -c "rm -f CH11_SEC02_1_HarmonicOscillator*.png"
//go:generate gd -o CH11_SEC02_1_HarmonicOscillator.md CH11_SEC02_1_HarmonicOscillator.go

package main

import (
	"cmp"
	"fmt"
	"image"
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
	const (
		l = 30.0
		n = 512
	)
	x := floats.Span(make([]float64, n), -l/2, l/2-l/n) // Spatial discretization
	fft := fourier.NewCmplxFFT(n)
	k := wavenumbers(fft, l)
	t := floats.Span(make([]float64, 100), 0, 19.8) // time domain collection points

	/*{md}
	Gonum does not provide an ODE solver, so the `odeint` function in the helper
	code below stands in for SciPy's. It works with complex values, so there is no
	need to separate the real and imaginary parts as the Python code does.
	*/

	u := make([]complex128, n)
	harmRHS := func(dst, ut []complex128) {
		fft.Sequence(u, ut)
		for i, x := range x {
			u[i] *= complex(x*x/n, 0) // Apply the potential, and normalize.
		}
		fft.Coefficients(dst, u)
		for i, k := range k {
			dst[i] = -0.5i * (k*k*ut[i] + dst[i])
		}
	}
	solve := func(center float64) [][]complex128 {
		u0 := make([]complex128, n) // initial conditions
		for i, x := range x {
			u0[i] = complex(math.Exp(-0.2*(x-center)*(x-center)), 0)
		}
		sol := odeint(harmRHS, fft.Coefficients(nil, u0), t, 1e-8)
		for _, ut := range sol {
			fft.Sequence(ut, ut)
			cmplxs.Scale(1.0/n, ut)
		}
		return sol
	}
	usol := solve(1)
	u2sol := solve(0)

	/*{md}
	Gonum does not provide 3D plots, so the surfaces and the axes are drawn by plotters
	in the helper code below. There is no perspective, unlike in Matplotlib's 3D plots,
	and the lighting is simpler. The surface is the magnitude of u, raised by two, and
	the same values are shown as shades of gray on the bottom of the box. The line is
	the shape of the potential.
	*/

	show.PNG(surfacePlot("u (1-centered)", x, t, usol), "", "")
	show.PNG(surfacePlot("u2 (0-centered)", x, t, u2sol), "", "")

	/*{md}
	Gonum's SVD only accepts real matrices, but the solutions are complex. The SVD of a
	complex matrix A+iB can be found from that of the real matrix

	    A -B
	    B  A

	which has the same singular values, with each repeated. The `leftSVD` function in
	the helper code below does this.

	The Python code also finds the SVD of the first solution joined to its mirror image,
	but does nothing with the result, so that is omitted here.
	*/

	uModes, s := leftSVD(usol)
	u2Modes, s2 := leftSVD(u2sol)

	show.PNG(valuesPlot("Singular values: u (1-centered)", s), "", "")
	show.PNG(valuesPlot("Singular values: u2 (0-centered)", s2), "", "")

	/*{md}
	The first plot below has the first five solutions of the quantum harmonic oscillator,
	which are Gauss-Hermite functions. The others have the real parts of the modes of the
	two solutions above. The modes of the solution that starts in the center are all
	symmetric, since that solution always is.

	The third exact solution differs from that of the Python code, which uses 4x² for
	the Hermite polynomial in place of 4x²-2.

	A complex singular vector can be multiplied by any number with a magnitude of one, so
	its real part depends on the software that found it. Here, the number is chosen to
	make the real part as large as possible, so the third mode of u differs from the one
	plotted by the Python code by more than its sign.
	*/

	// Only plot modes for x between -5 and 5.
	from, _ := slices.BinarySearch(x, -5)
	to, _ := slices.BinarySearch(x, 5)
	hermite := []func(x float64) float64{
		func(x float64) float64 { return 1 },
		func(x float64) float64 { return 2 * x },
		func(x float64) float64 { return 4*x*x - 2 },
		func(x float64) float64 { return 8*x*x*x - 12*x },
		func(x float64) float64 { return 16*x*x*x*x - 48*x*x + 12 },
	}
	exact, centered, offset := plot.New(), plot.New(), plot.New()
	exact.Y.Label.Text = "exact"
	centered.Y.Label.Text = "u2"
	offset.Y.Label.Text = "u"
	offset.X.Label.Text = "x"
	for j, h := range hermite {
		phi := make([]float64, n)
		for i, x := range x {
			phi[i] = math.Exp(-x*x/2) * h(x)
		}
		floats.Scale(1/floats.Norm(phi, 2), phi)
		exactLine := line(slicesToXYs(x[from:to], phi[from:to]), mplColors[j], 2)
		exact.Add(exactLine)
		exact.Legend.Add(fmt.Sprintf("mode %d", j+1), exactLine)
		centered.Add(line(slicesToXYs(x[from:to], realOf(u2Modes[j][from:to])), mplColors[j], 2))
		offset.Add(line(slicesToXYs(x[from:to], realOf(uModes[j][from:to])), mplColors[j], 2))
	}
	exact.Legend.Top = true
	img := vgimg.New(24*vg.Centimeter, 20*vg.Centimeter)
	drawAligned(draw.New(img), exact, centered, offset)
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

// surfacePlot returns an image of the magnitudes of u, which has a row for each
// time, as a surface above a shaded floor.
func surfacePlot(title string, x, t []float64, u [][]complex128) image.Image {
	const base = 2 // The height of the surface where u is zero.

	z := mat.NewDense(len(t), len(x), nil)
	z.Apply(func(i, j int, _ float64) float64 { return cmplx.Abs(u[i][j]) }, z)

	v := view{min: [3]float64{-15, 0, 0}, max: [3]float64{15, 20, 4.1}, azim: -60, elev: 30}
	// The ends of the potential are left out, since they are above the box.
	var potential plotter.XYs
	for _, x := range x[11 : len(x)-12] {
		potential = append(potential, v.at([3]float64{x, 20, x*x/100 + base}))
	}

	p := plot.New()
	p.Title.Text = title
	p.HideAxes()
	p.Add(
		frame{v},
		// The potential is on the far side of the box, so the surface is
		// drawn over it.
		surface{view: v, x: x, y: t, z: z, flat: true},
		line(potential, color.Black, 2),
		surface{view: v, x: x, y: t, z: z, base: base},
	)
	img := vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	p.Draw(draw.New(img))
	return img.Image()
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

// surface is a plotter that draws z, which has a row for each y and a column for
// each x, as a surface made of four-sided patches.
type surface struct {
	view
	x, y []float64
	z    *mat.Dense
	base float64 // The height at which zero is drawn.
	flat bool    // Whether to show z by color alone, with every patch at base.
}

var _ plot.Plotter = surface{}

func (s surface) Plot(c draw.Canvas, p *plot.Plot) {
	trX, trY := p.Transforms(&c)
	hi := mat.Max(s.z)

	type patch struct {
		corners []vg.Point
		near    float64
		color   color.Color
	}
	var patches []patch
	const step = 4 // The number of columns covered by each patch.
	for i := range s.y[1:] {
		for j := 0; j < len(s.x)-1; j += step {
			right := min(j+step, len(s.x)-1)
			var (
				pa     patch
				z      [4]float64
				height float64
			)
			for k, corner := range [][2]int{{i, j}, {i, right}, {i + 1, right}, {i + 1, j}} {
				z[k] = s.z.At(corner[0], corner[1])
				height += z[k] / 4
				pt := [3]float64{s.x[corner[1]], s.y[corner[0]], s.base}
				if !s.flat {
					pt[2] += z[k]
				}
				at, _ := s.project(pt)
				pa.corners = append(pa.corners, vg.Point{X: trX(at.X), Y: trY(at.Y)})

				// Use the position below the corner to find what is nearer,
				// so that the height of a patch does not affect the order.
				pt[2] = s.base
				_, near := s.project(pt)
				pa.near += near
			}
			bright := height / hi
			if !s.flat {
				// Light the surface from the left, so that slopes facing
				// that way are bright.
				slope := (z[1] + z[2] - z[0] - z[3]) / 2 / (s.x[right] - s.x[j])
				bright = 0.3 + 0.35*height/hi + 0.35*slope/math.Hypot(1, slope)
			}
			pa.color = color.Gray{Y: uint8(255 * min(max(0, bright), 1))}
			patches = append(patches, pa)
		}
	}

	// Work towards the viewer so that nearer parts are drawn over farther parts.
	slices.SortFunc(patches, func(a, b patch) int { return cmp.Compare(a.near, b.near) })
	for _, pa := range patches {
		c.FillPolygon(pa.color, pa.corners)
		// Hide the gaps between patches.
		c.StrokeLines(draw.LineStyle{Color: pa.color, Width: vg.Points(0.5)}, append(pa.corners, pa.corners[0]))
	}
}

// leftSVD returns the left singular vectors of the matrix with the given columns,
// and its singular values in descending order. The phase of each vector is chosen
// to make its real part as large as possible.
func leftSVD(cols [][]complex128) (u [][]complex128, s []float64) {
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
	var svd mat.SVD
	ok := svd.Factorize(a, mat.SVDThinU)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	var vecs mat.Dense
	svd.UTo(&vecs)
	vals := svd.Values(nil)

	for j := 0; j < len(vals); j += 2 {
		v := make([]complex128, n)
		var sum complex128
		for i := range v {
			v[i] = complex(vecs.At(i, j), vecs.At(i+n, j))
			sum += v[i] * v[i]
		}
		cmplxs.Scale(cmplx.Rect(1, -cmplx.Phase(sum)/2), v)
		u = append(u, v)
		s = append(s, vals[j])
	}
	return u, s
}

// valuesPlot returns an image of the singular values in s as percentages of their
// sum.
func valuesPlot(title string, s []float64) image.Image {
	p := plot.New()
	p.Title.Text = title
	p.Add(scatter(indexed(percentages(s)), color.Black, 2.5, draw.CircleGlyph{}))
	img := vgimg.New(24*vg.Centimeter, 12*vg.Centimeter)
	p.Draw(draw.New(img))
	return img.Image()
}

func scatter(xy plotter.XYs, col color.Color, radius vg.Length, glyph draw.GlyphDrawer) *plotter.Scatter {
	s, err := plotter.NewScatter(xy)
	if err != nil {
		log.Fatal(err)
	}
	s.GlyphStyle = draw.GlyphStyle{Color: col, Radius: radius, Shape: glyph}
	return s
}

// indexed returns the points with y-values y and x-values that are their indices.
func indexed(y []float64) plotter.XYs {
	xy := make(plotter.XYs, len(y))
	for i, v := range y {
		xy[i] = plotter.XY{X: float64(i), Y: v}
	}
	return xy
}

// percentages returns the values in s as percentages of their sum.
func percentages(s []float64) []float64 {
	return floats.ScaleTo(make([]float64, len(s)), 100/floats.Sum(s), s)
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

// mplColors holds the first of Matplotlib's default colors.
var mplColors = []color.Color{
	color.RGBA{R: 31, G: 119, B: 180, A: 255},
	color.RGBA{R: 255, G: 127, B: 14, A: 255},
	color.RGBA{R: 44, G: 160, B: 44, A: 255},
	color.RGBA{R: 214, G: 39, B: 40, A: 255},
	color.RGBA{R: 148, G: 103, B: 189, A: 255},
}

// drawAligned draws the plots in p to dc in a column with their x-axes aligned.
func drawAligned(dc draw.Canvas, p ...*plot.Plot) {
	rows := make([][]*plot.Plot, len(p))
	for i, p := range p {
		rows[i] = []*plot.Plot{p}
	}
	tiles := draw.Tiles{Rows: len(p), Cols: 1, PadY: 5 * vg.Millimeter}
	for i, row := range plot.Align(rows, tiles, dc) {
		p[i].Draw(row[0])
	}
}

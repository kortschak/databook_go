//go:generate bash -c "rm -f CH07_SEC01_SimulateLorenz*.png"
//go:generate gd -o CH07_SEC01_SimulateLorenz.md CH07_SEC01_SimulateLorenz.go

package main

import (
	"image/color"
	"log"
	"math"
	"slices"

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
	// Simulate the Lorenz System
	const (
		dt    = 0.001
		steps = 50000
		beta  = 8.0 / 3
		sigma = 10
		rho   = 28
	)

	t := floats.Span(make([]float64, steps+1), 0, steps*dt)
	lorenzDeriv := func(dst, y []float64) {
		dst[0] = sigma * (y[1] - y[0])
		dst[1] = y[0]*(rho-y[2]) - y[1]
		dst[2] = y[0]*y[1] - beta*y[2]
	}
	x0 := []float64{0, 1, 20}

	/*{md}
	Gonum does not provide an ODE solver, so the `odeint` function in the helper code
	below stands in for SciPy's.
	*/

	x := odeint(lorenzDeriv, x0, t, 1e-12)

	/*{md}
	Gonum does not provide 3D plots, so the axes are drawn by a plotter in the helper
	code and the trajectory is projected onto the plane of the plot. There is no
	perspective, unlike in Matplotlib's 3D plots.

	The red point is the start of the trajectory. The Python code gives its z value to
	`plt.scatter`, which uses it as the size of the point, so the point is drawn at z=0
	there.

	The system is chaotic, so small differences between solvers grow with time. This
	trajectory is within 0.01 of the one found by SciPy until t is about 20, but they
	are unrelated from about t=25.
	*/

	look := around(-113, 18, x)
	p := plot.New()
	p.HideAxes()
	p.Add(
		frame{look},
		line(look.projectRows(x), mplBlue, 1),
		scatter(look.projectRows(mat.NewDense(1, 3, x0)), red, 2.5, draw.CircleGlyph{}),
	)
	img := vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// odeint returns the solution to dy/dt = rhs(y) with a row for each of the times
// in t, starting from y0 at t[0]. The rhs function must write the derivative of y
// into dst and must not modify y. Steps are taken using the Dormand-Prince 5(4)
// method with the step size chosen to keep the estimated error of each element of
// y within tol, relative to the greater of one and its magnitude.
func odeint(rhs func(dst, y []float64), y0, t []float64, tol float64) *mat.Dense {
	k := make([][]float64, len(dormandPrince))
	for i := range k {
		k[i] = make([]float64, len(y0))
	}
	y := slices.Clone(y0)
	next := make([]float64, len(y0))
	errs := make([]float64, len(y0))

	sol := mat.NewDense(len(t), len(y0), nil)
	sol.SetRow(0, y0)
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
					floats.AddScaled(next, step*a, k[j])
				}
				rhs(k[s], next)
			}
			clear(errs)
			for s, e := range dormandPrinceErr {
				floats.AddScaled(errs, step*e, k[s])
			}

			var worst float64
			for j, e := range errs {
				scale := tol * math.Max(1, math.Abs(y[j]))
				worst = math.Max(worst, math.Abs(e)/scale)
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
		sol.SetRow(i+1, y)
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

// around returns the view of the box that surrounds all the points in the rows of
// paths, seen from the given azimuth and elevation.
func around(azim, elev float64, paths ...*mat.Dense) view {
	v := view{azim: azim, elev: elev}
	for i := range v.min {
		v.min[i], v.max[i] = math.Inf(1), math.Inf(-1)
		for _, x := range paths {
			col := x.ColView(i)
			v.min[i] = math.Min(v.min[i], mat.Min(col))
			v.max[i] = math.Max(v.max[i], mat.Max(col))
		}
		pad := (v.max[i] - v.min[i]) / 20
		v.min[i] -= pad
		v.max[i] += pad
	}
	return v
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

// projectRows returns the positions of the points in the rows of x.
func (v view) projectRows(x *mat.Dense) plotter.XYs {
	rows, _ := x.Dims()
	xy := make(plotter.XYs, rows)
	for i := range xy {
		xy[i], _ = v.project([3]float64(x.RawRowView(i)))
	}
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

func scatter(xy plotter.XYs, col color.Color, radius vg.Length, glyph draw.GlyphDrawer) *plotter.Scatter {
	s, err := plotter.NewScatter(xy)
	if err != nil {
		log.Fatal(err)
	}
	s.GlyphStyle = draw.GlyphStyle{Color: col, Radius: radius, Shape: glyph}
	return s
}

var red = color.RGBA{R: 255, A: 255}

var mplBlue = color.RGBA{R: 31, G: 119, B: 180, A: 255}

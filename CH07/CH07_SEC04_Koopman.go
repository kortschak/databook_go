//go:generate bash -c "rm -f CH07_SEC04_Koopman*.png"
//go:generate gd -o CH07_SEC04_Koopman.md CH07_SEC04_Koopman.go

package main

import (
	"cmp"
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
	const (
		mu     = -0.05
		lambda = -1
	)
	a := mat.NewDense(3, 3, []float64{ // Koopman linear dynamics
		mu, 0, 0,
		0, lambda, -lambda,
		0, 0, 2 * mu,
	})
	var eig mat.Eigen
	ok := eig.Factorize(a, mat.EigenRight)
	if !ok {
		log.Fatal("failed to find eigenvalues")
	}
	var t mat.CDense
	eig.VectorsTo(&t)
	slope := real(t.At(2, 2) / t.At(1, 2)) // slope of stable subspace (green)

	/*{md}
	SciPy's `odeint` finds the trajectories in the Python code. Gonum does not provide
	an ODE solver, but the system is linear, so it is not needed here. The solution is
	the initial state multiplied by the matrix exponential of A*t, which Gonum does
	provide.
	*/

	// Koopman trajectories
	const (
		dt    = 0.01
		steps = 100000
	)
	yA := trajectory(a, []float64{1.5, -1, 2.25}, dt, steps)
	yB := trajectory(a, []float64{1, -1, 1}, dt, steps)
	yC := trajectory(a, []float64{2, -1, 4}, dt, steps)

	/*{md}
	Gonum does not provide 3D plots, so the surfaces and the axes are drawn by plotters
	in the helper code below. There is no perspective, unlike in Matplotlib's 3D plots.
	*/

	look := view{min: [3]float64{-4, -1, -1}, max: [3]float64{4, 4, 4}, azim: -105, elev: 8}
	p := plot.New()
	p.HideAxes()
	p.Add(frame{view: look, names: [3]string{"y1", "y2", "y3"}})

	// Plot invariant surfaces
	p.Add(surfaces{view: look, sheets: []sheet{
		{ // Attracting manifold y_2 = y_1^2  (red manifold)
			at:   func(u, v float64) [3]float64 { return [3]float64{u, u * u, v} },
			umin: -2, umax: 2, vmin: -1, vmax: 4,
			color: color.NRGBA{R: 255, A: 26},
		},
		{ // Invariant set y_3 = y_1^2  (blue manifold)
			at:   func(u, v float64) [3]float64 { return [3]float64{u, v, u * u} },
			umin: -2, umax: 2, vmin: -1, vmax: 4,
			color: color.NRGBA{B: 255, A: 26},
		},
		{ // Stable invariant subspace of Koopman linear system  (green plane)
			at:   func(u, v float64) [3]float64 { return [3]float64{u, v, slope * v} },
			umin: -2, umax: 2, vmin: 0, vmax: 4,
			color: color.NRGBA{R: 77, G: 179, B: 77, A: 179},
		},
	}})

	bottom := func(pt [3]float64) [3]float64 { return [3]float64{pt[0], pt[1], -1} }
	var greenBlue, redBlue, redFloor plotter.XYs
	for _, x := range floats.Span(make([]float64, 41), -2, 2) {
		// Intersection of green and blue surfaces
		greenBlue = append(greenBlue, look.at([3]float64{x, x * x / slope, x * x}))
		// Intersection of red and blue surfaces
		redBlue = append(redBlue, look.at([3]float64{x, x * x, x * x}))
		redFloor = append(redFloor, look.at(bottom([3]float64{x, x * x, x * x})))
	}
	p.Add(line(greenBlue, green, 2))
	for _, xy := range []plotter.XYs{redBlue, redFloor} {
		l := line(xy, red, 2)
		l.LineStyle.Dashes = []vg.Length{7, 3}
		p.Add(l)
	}

	// Plot Koopman Trajectories
	for _, y := range []*mat.Dense{yA, yB, yC} {
		p.Add(line(look.projectRows(y), color.Black, 1.5))
		flat := mat.DenseCopyOf(y)
		flat.Apply(func(_, j int, v float64) float64 {
			if j == 2 {
				return -1
			}
			return v
		}, flat)
		p.Add(line(look.projectRows(flat), color.Black, 1))
	}
	ends := plotter.XYs{look.at([3]float64{0, 0, 0}), look.at([3]float64{0, 0, -1})}
	p.Add(scatter(ends, color.Black, 3, draw.CircleGlyph{}))

	img := vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// trajectory returns the solution to dy/dt = a*y starting from y0, with a row for
// the start and for each of the given number of steps of length dt.
func trajectory(a *mat.Dense, y0 []float64, dt float64, steps int) *mat.Dense {
	var step mat.Dense
	step.Scale(dt, a)
	step.Exp(&step)
	y := mat.NewDense(steps+1, len(y0), nil)
	y.SetRow(0, y0)
	for i := range steps {
		next := mat.NewVecDense(len(y0), y.RawRowView(i+1))
		next.MulVec(&step, y.RowView(i))
	}
	return y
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
	names [3]string // The names of the axes.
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

		// Name the axis beyond the labels at its middle.
		label[i] = (f.min[i] + f.max[i]) / 2
		at := point(label)
		if i == 2 {
			at.X += vg.Points(25)
		} else {
			at.Y -= vg.Points(25)
		}
		c.FillText(p.X.Label.TextStyle, at, f.names[i])
		c.StrokeLine2(edge, point(from).X, point(from).Y, point(to).X, point(to).Y)
	}
}

// DataRange returns a range that has room for the box and its labels.
func (f frame) DataRange() (xmin, xmax, ymin, ymax float64) {
	return -0.9, 0.9, -0.9, 0.9
}

// surfaces is a plotter that draws sheets made of four-sided patches.
type surfaces struct {
	view
	sheets []sheet
}

// sheet is the surface of points at(u, v) for u and v within the given limits.
type sheet struct {
	at         func(u, v float64) [3]float64
	umin, umax float64
	vmin, vmax float64
	color      color.Color
}

var _ plot.Plotter = surfaces{}

func (s surfaces) Plot(c draw.Canvas, p *plot.Plot) {
	trX, trY := p.Transforms(&c)

	type patch struct {
		corners []vg.Point
		near    float64
		color   color.Color
	}
	var patches []patch
	const n = 50 // The number of patches in each direction.
	for _, sh := range s.sheets {
		for i := range n {
			for j := range n {
				pa := patch{color: sh.color}
				for _, corner := range [][2]int{{i, j}, {i, j + 1}, {i + 1, j + 1}, {i + 1, j}} {
					u := sh.umin + (sh.umax-sh.umin)*float64(corner[0])/n
					v := sh.vmin + (sh.vmax-sh.vmin)*float64(corner[1])/n
					at, near := s.project(sh.at(u, v))
					pa.corners = append(pa.corners, vg.Point{X: trX(at.X), Y: trY(at.Y)})
					pa.near += near
				}
				patches = append(patches, pa)
			}
		}
	}

	// Work towards the viewer so that nearer parts are drawn over farther parts.
	slices.SortFunc(patches, func(a, b patch) int { return cmp.Compare(a.near, b.near) })
	for _, pa := range patches {
		c.FillPolygon(pa.color, pa.corners)
	}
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

var green = color.RGBA{G: 128, A: 255}

var red = color.RGBA{R: 255, A: 255}

//go:generate bash -c "rm -f CH01_SEC03_Rotation*.png"
//go:generate gd -o CH01_SEC03_Rotation.md CH01_SEC03_Rotation.go

package main

import (
	"cmp"
	"image/color"
	"math"
	"slices"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/palette"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	theta := []float64{math.Pi / 15, -math.Pi / 9, -math.Pi / 20}
	sigma := mat.NewDiagDense(3, []float64{3, 1, 0.5}) // Scale x, then y, then z

	// Rotation about x axis
	sin, cos := math.Sincos(theta[0])
	rx := mat.NewDense(3, 3, []float64{
		1, 0, 0,
		0, cos, -sin,
		0, sin, cos,
	})

	// Rotation about y axis
	sin, cos = math.Sincos(theta[1])
	ry := mat.NewDense(3, 3, []float64{
		cos, 0, sin,
		0, 1, 0,
		-sin, 0, cos,
	})

	// Rotation about z axis
	sin, cos = math.Sincos(theta[2])
	rz := mat.NewDense(3, 3, []float64{
		cos, -sin, 0,
		sin, cos, 0,
		0, 0, 1,
	})

	// Rotate and scale
	var x mat.Dense
	x.Product(rz, ry, rx, sigma)

	// Each column of sphere is a point, with n points on each of n meridians.
	const n = 31
	sphere := mat.NewDense(3, n*n, nil)
	for i := 0; i < n; i++ {
		sinU, cosU := math.Sincos(2*math.Pi*float64(i)/(n-1) - math.Pi)
		for j := 0; j < n; j++ {
			sinV, cosV := math.Sincos(math.Pi * float64(j) / (n - 1))
			sphere.SetCol(i*n+j, []float64{cosU * sinV, sinU * sinV, cosV})
		}
	}
	var ellipsoid mat.Dense
	ellipsoid.Mul(&x, sphere)

	/*{md}
	Gonum does not provide 3D plots, so the surfaces and their axes are drawn by
	plotters in the helper code below. There is no perspective, unlike in
	Matplotlib's 3D plots. The color of each part of the ellipsoid is that of the
	part of the sphere that it came from, and as in the Python code the colors only
	cover the upper half of the sphere.
	*/

	v := view{
		min: [3]float64{-2, -2, -2}, max: [3]float64{2, 2, 2},
		azim: -60, elev: 30,
	}
	height := sphere.RawRowView(2)
	img := vgimg.New(24*vg.Centimeter, 12*vg.Centimeter)
	tiles := draw.Tiles{Rows: 1, Cols: 2}
	for i, points := range []*mat.Dense{sphere, &ellipsoid} {
		p := plot.New()
		p.HideAxes()
		p.Add(frame{v}, surface{view: v, points: points, n: n, height: height})
		p.Draw(tiles.At(draw.New(img), i, 0))
	}
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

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

// surface is a plotter that draws a surface made of four-sided patches. Each
// column of points is a corner, with n corners in each row of the surface. The
// patches are colored by the values in height, from zero to one.
type surface struct {
	view
	points *mat.Dense
	n      int
	height []float64
}

var _ plot.Plotter = surface{}

func (s surface) Plot(c draw.Canvas, p *plot.Plot) {
	colors := palette.Rainbow(256, palette.Blue, palette.Red, 1, 1, 1).Colors()
	trX, trY := p.Transforms(&c)

	type patch struct {
		corners []vg.Point
		near    float64
		color   color.Color
	}
	var patches []patch
	_, cols := s.points.Dims()
	for i := 0; i < cols-s.n; i++ {
		if i%s.n == s.n-1 {
			continue
		}
		var pa patch
		var height float64
		for _, j := range []int{i, i + 1, i + s.n + 1, i + s.n} {
			at, near := s.project([3]float64(mat.Col(nil, j, s.points)))
			pa.corners = append(pa.corners, vg.Point{X: trX(at.X), Y: trY(at.Y)})
			pa.near += near
			height += s.height[j] / 4
		}
		// Set the opacity here as Rainbow gives the wrong colors when alpha is
		// not one.
		col := color.NRGBAModel.Convert(colors[int(math.Max(0, height)*float64(len(colors)-1))]).(color.NRGBA)
		col.A = 153
		pa.color = col
		patches = append(patches, pa)
	}

	// Work towards the viewer so that nearer parts are drawn over farther parts.
	slices.SortFunc(patches, func(a, b patch) int { return cmp.Compare(a.near, b.near) })
	edge := draw.LineStyle{Color: color.Black, Width: vg.Points(0.25)}
	for _, pa := range patches {
		c.FillPolygon(pa.color, pa.corners)
		c.StrokeLines(edge, append(pa.corners, pa.corners[0]))
	}
}

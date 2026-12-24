//go:generate bash -c "rm -f CH01_SEC05_2_OvarianCancer*.png"
//go:generate gd -o CH01_SEC05_2_OvarianCancer.md CH01_SEC05_2_OvarianCancer.go

package main

import (
	"encoding/csv"
	"image/color"
	"log"
	"math"
	"os"
	"path/filepath"
	"strconv"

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
	obs := readObservations(filepath.FromSlash("../DATA/ovariancancer_obs.csv"))
	grp := readCSV(filepath.FromSlash("../DATA/ovariancancer_grp.csv"))

	var svd mat.SVD
	ok := svd.Factorize(obs, mat.SVDThin)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	var v mat.Dense
	svd.VTo(&v)
	s := svd.Values(nil)

	p1 := []*plot.Plot{plot.New(), plot.New()}
	p1[0].Title.Text = "Singular values"
	p1[0].Y.Scale = plot.LogScale{}
	p1[0].Y.Tick.Marker = plot.LogTicks{Prec: -1}
	values, points := linePoints(s, color.Black)
	p1[0].Add(values, points)
	p1[1].Title.Text = "Cumulative sum"
	cumsum := floats.CumSum(make([]float64, len(s)), s)
	floats.Scale(1/floats.Sum(s), cumsum)
	values, points = linePoints(cumsum, color.Black)
	p1[1].Add(values, points)

	img := vgimg.New(24*vg.Centimeter, 12*vg.Centimeter)
	tiles := draw.Tiles{Rows: 1, Cols: 2, PadX: 5 * vg.Millimeter}
	for i, p := range p1 {
		p.Draw(tiles.At(draw.New(img), i, 0))
	}
	show.PNG(img.Image(), "", "")

	/*{md}
	Gonum does not provide 3D plots, so the axes are drawn by a plotter in the
	helper code below and the points are projected onto the plane of the plot.
	There is no perspective, unlike in Matplotlib's 3D plots. The signs of singular
	vectors are arbitrary, so the points may be reversed along any of the axes when
	compared with other software.
	*/

	// Project the observations onto the first three right singular vectors
	rows, cols := obs.Dims()
	var proj mat.Dense
	proj.Mul(obs, v.Slice(0, cols, 0, 3))

	look := view{azim: 20, elev: 25}
	for i := range look.min {
		col := mat.Col(nil, i, &proj)
		pad := (floats.Max(col) - floats.Min(col)) / 20
		look.min[i] = floats.Min(col) - pad
		look.max[i] = floats.Max(col) + pad
	}
	var cancer, normal plotter.XYs
	for i := 0; i < rows; i++ {
		at, _ := look.project([3]float64(proj.RawRowView(i)))
		if grp[i][0] == "Cancer" {
			cancer = append(cancer, at)
		} else {
			normal = append(normal, at)
		}
	}
	cancerPoints := scatter(cancer, color.RGBA{R: 255, A: 255}, 3, draw.CrossGlyph{})
	normalPoints := scatter(normal, color.RGBA{B: 255, A: 255}, 3, draw.CircleGlyph{})

	p2 := plot.New()
	p2.HideAxes()
	p2.Add(frame{look}, cancerPoints, normalPoints)
	p2.Legend.Top = true
	p2.Legend.Add("Cancer", cancerPoints)
	p2.Legend.Add("Normal", normalPoints)
	img = vgimg.New(16*vg.Centimeter, 16*vg.Centimeter)
	p2.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// readObservations returns the matrix held in the CSV file at path.
func readObservations(path string) *mat.Dense {
	records := readCSV(path)
	dst := mat.NewDense(len(records), len(records[0]), nil)
	for i, r := range records {
		for j, s := range r {
			v, err := strconv.ParseFloat(s, 64)
			if err != nil {
				log.Fatal(err)
			}
			dst.Set(i, j, v)
		}
	}
	return dst
}

func readCSV(path string) [][]string {
	f, err := os.Open(path)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	records, err := csv.NewReader(f).ReadAll()
	if err != nil {
		log.Fatal(err)
	}
	if len(records) == 0 {
		log.Fatalf("%s is empty", path)
	}
	return records
}

func linePoints(s []float64, col color.Color) (*plotter.Line, *plotter.Scatter) {
	l, p, err := plotter.NewLinePoints(sliceToXYs(s))
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
	p.GlyphStyle = draw.GlyphStyle{Color: col, Radius: 2, Shape: draw.CircleGlyph{}}
	return l, p
}

func sliceToXYs(s []float64) plotter.XYs {
	xy := make(plotter.XYs, len(s))
	for i, v := range s {
		xy[i] = plotter.XY{X: float64(i), Y: v}
	}
	return xy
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

func scatter(xy plotter.XYs, col color.Color, radius vg.Length, glyph draw.GlyphDrawer) *plotter.Scatter {
	s, err := plotter.NewScatter(xy)
	if err != nil {
		log.Fatal(err)
	}
	s.GlyphStyle = draw.GlyphStyle{Color: col, Radius: radius, Shape: glyph}
	return s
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

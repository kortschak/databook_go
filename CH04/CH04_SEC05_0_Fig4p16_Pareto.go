//go:generate bash -c "rm -f CH04_SEC05_0_Fig4p16_Pareto*.png"
//go:generate gd -o CH04_SEC05_0_Fig4p16_Pareto.md CH04_SEC05_0_Fig4p16_Pareto.go

package main

import (
	"image/color"
	"log"
	"math/rand"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	rnd := rand.New(rand.NewSource(1))
	var x, y, y2 []float64
	for i := 2; i < 50; i++ {
		v := float64(i) / 10
		x = append(x, v)
		y = append(y, 1/v)
		y2 = append(y2, 1/v+0.5*rnd.NormFloat64())
	}
	var x3, y3 []float64
	for i := 0; i < 5; i++ {
		for j, v := range y2 {
			x3 = append(x3, x[j])
			y3 = append(y3, v+2*rnd.Float64()+1)
		}
	}

	curve := line(x, y, color.Black)
	curve.LineStyle.Width = 1.5
	box, err := plotter.NewPolygon(plotter.XYs{{X: 0.5, Y: 0.4}, {X: 1.4, Y: 0.4}, {X: 1.4, Y: 2}, {X: 0.5, Y: 2}})
	if err != nil {
		log.Fatal(err)
	}
	box.Color = color.NRGBA{R: 128, G: 128, B: 128, A: 153}
	box.LineStyle.Width = 0.75

	p := plot.New()
	addPoints(p, x, y2, color.RGBA{R: 255, B: 255, A: 255})
	addPoints(p, x3, y3, color.RGBA{G: 255, A: 255})
	p.Add(box, curve)
	p.X.Min, p.X.Max = 0.2, 4
	p.Y.Min, p.Y.Max = 0, 5.5
	c := vgimg.New(15*vg.Centimeter, 15*vg.Centimeter)
	p.Draw(draw.New(c))
	show.PNG(c.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

func line(x, y []float64, col color.Color) *plotter.Line {
	l, err := plotter.NewLine(slicesToXYs(x, y))
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
	return l
}

// addPoints adds the points in x and y to p as filled circles with black edges.
func addPoints(p *plot.Plot, x, y []float64, col color.Color) {
	for _, style := range []draw.GlyphStyle{
		{Color: col, Radius: 4, Shape: draw.CircleGlyph{}},
		{Color: color.Black, Radius: 4, Shape: draw.RingGlyph{}},
	} {
		s, err := plotter.NewScatter(slicesToXYs(x, y))
		if err != nil {
			log.Fatal(err)
		}
		s.GlyphStyle = style
		p.Add(s)
	}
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

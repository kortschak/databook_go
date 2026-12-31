//go:generate bash -c "rm -f CH11_SEC01_1_Fig11p1*.png"
//go:generate gd -o CH11_SEC01_1_Fig11p1.md CH11_SEC01_1_Fig11p1.go

package main

import (
	"image/color"
	"log"
	"math"
	"math/cmplx"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/cmplxs"
	"gonum.org/v1/gonum/dsp/fourier"
	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	const (
		l = 20.0
		n = 80
	)
	x := floats.Span(make([]float64, n), -l/2, l/2-l/n)

	black := color.Black
	red := color.RGBA{R: 255, A: 255}
	blue := color.RGBA{B: 255, A: 255}
	gaussians := []struct {
		width float64
		color color.Color
	}{
		{10, blue},
		{0.1, red},
		{1, black},
	}

	fft := fourier.NewCmplxFFT(n)
	km := make([]float64, n)
	for i := range km {
		km[i] = math.Round(n * fft.Freq(fft.ShiftIdx(i)))
	}

	/*{md}
	The coefficients are put in order of frequency before they are plotted. The Python
	code plots them in the order that the FFT returns them, which adds a line across
	its plot from the highest frequency to the lowest.
	*/

	space, freq := plot.New(), plot.New()
	space.Title.Text = "u(x)"
	freq.Title.Text = "uhat(k)"
	var u, ut [][]complex128
	for _, g := range gaussians {
		v := make([]complex128, n)
		for i, x := range x {
			v[i] = complex(math.Exp(-g.width*x*x), 0)
		}
		vt := fft.Coefficients(nil, v)
		u = append(u, v)
		ut = append(ut, vt)

		mag := make([]float64, n)
		for i := range mag {
			mag[i] = cmplx.Abs(vt[fft.ShiftIdx(i)])
		}
		floats.Scale(1/floats.Max(mag), mag)
		addLinePoints(space, slicesToXYs(x, realOf(v)), g.color)
		addLinePoints(freq, slicesToXYs(km, mag), g.color)
	}
	img := vgimg.New(24*vg.Centimeter, 12*vg.Centimeter)
	drawTiles(draw.New(img), 2, space, freq)
	show.PNG(img.Image(), "", "")

	/*{md}
	Each function is now rebuilt from its lowest frequencies. Keeping frequencies up to
	m in both directions gives 2m+1 modes, since there is one for zero.

	The errors here are smaller than those of the Python code at the same position on
	the axis. It starts with no modes at all, which is the flat line in its plot, and it
	keeps three fewer modes than the number on the axis of its plot of the errors. It
	also keeps one more negative frequency than positive ones, so what it rebuilds is
	not quite real.
	*/

	// Only the approximations of the black function are plotted.
	approx := plot.New()
	modes := make([]float64, 19)
	errs := make([][]float64, len(gaussians))
	for j := range modes {
		m := j + 1
		modes[j] = float64(2*m + 1)
		for i, g := range gaussians {
			low := lowPass(fft, ut[i], m)
			errs[i] = append(errs[i], cmplxs.Distance(u[i], low, 2))
			if g.width == 1 {
				approx.Add(line(slicesToXYs(x, realOf(low)), black, 1))
			}
		}
	}
	img = vgimg.New(24*vg.Centimeter, 12*vg.Centimeter)
	approx.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	p := plot.New()
	p.X.Label.Text = "# of modes"
	p.Y.Label.Text = "Error"
	p.Y.Scale = plot.LogScale{}
	p.Y.Tick.Marker = plot.LogTicks{Prec: -1}
	p.Add(plotter.NewGrid())
	for i, g := range gaussians {
		p.Add(line(slicesToXYs(modes, errs[i]), g.color, 2))
	}
	img = vgimg.New(24*vg.Centimeter, 12*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// addLinePoints adds the points in xy to p, joined by a line.
func addLinePoints(p *plot.Plot, xy plotter.XYs, col color.Color) {
	l, s, err := plotter.NewLinePoints(xy)
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
	s.GlyphStyle = draw.GlyphStyle{Color: col, Radius: 2.5, Shape: draw.CircleGlyph{}}
	p.Add(l, s)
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

// lowPass returns the sequence with the given coefficients after removing those
// with frequencies above m cycles in the length of the sequence.
func lowPass(fft *fourier.CmplxFFT, coeffs []complex128, m int) []complex128 {
	n := fft.Len()
	low := make([]complex128, n)
	for i, c := range coeffs {
		if math.Abs(fft.Freq(i)*float64(n)) < float64(m)+0.5 {
			low[i] = c / complex(float64(n), 0)
		}
	}
	return fft.Sequence(low, low)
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

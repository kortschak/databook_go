//go:generate bash -c "rm -f CH02_SEC01_2_Gibbs_Movie*.gif"
//go:generate gd -o CH02_SEC01_2_Gibbs_Movie.md CH02_SEC01_2_Gibbs_Movie.go

package main

import (
	"image"
	"image/color"
	"image/gif"
	"log"
	"math"
	"os"

	drawimg "golang.org/x/image/draw"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	// Define domain
	dx := 0.01
	l := 10.0
	n := int(math.Round(l/dx)) + 1
	x := floats.Span(make([]float64, n), 0, l)
	nQuart := n / 4

	// Define square wave
	f := make([]float64, n)
	floats.AddConst(1, f[nQuart:3*nQuart])

	// Compute Fourier series, adding a frame to the movie for each harmonic
	fFS := make([]float64, n)
	floats.AddConst(floats.Sum(f)*dx/l, fFS)
	var movie gif.GIF
	addFrame(&movie, x, f, fFS)
	for k := 1; k <= 100; k++ {
		addHarmonic(fFS, f, x, k, dx, l)
		addFrame(&movie, x, f, fFS)
	}
	movie.Delay[len(movie.Delay)-1] = 200 // Pause before repeating.

	/*{md}
	The `show` package does not have a function for animated images, so write the
	movie to a file and link to it.
	*/

	const name = "CH02_SEC01_2_Gibbs_Movie.gif"
	writeGIF(name, &movie)
	show.Markdown("> ![](" + name + ")\n")
}

/*{md}
The code below is helper code only.
*/

// addFrame adds a plot of f and its Fourier series approximation to movie.
func addFrame(movie *gif.GIF, x, f, fFS []float64) {
	p := plot.New()
	p.Add(
		line(x, f, color.RGBA{A: 255}),
		line(x, fFS, color.RGBA{R: 255, A: 255}),
	)
	p.X.Min, p.X.Max = x[0], x[len(x)-1]
	p.Y.Min, p.Y.Max = -0.2, 1.2
	c := vgimg.New(12*vg.Centimeter, 12*vg.Centimeter)
	p.Draw(draw.New(c))

	img := c.Image()
	frame := image.NewPaletted(img.Bounds(), framePalette())
	drawimg.Draw(frame, frame.Bounds(), img, img.Bounds().Min, drawimg.Src)
	movie.Image = append(movie.Image, frame)
	movie.Delay = append(movie.Delay, 5) // Hundredths of a second.
}

// framePalette returns the blends between each pair of white, black and red
// needed to draw anti-aliased black and red lines on white.
func framePalette() color.Palette {
	const steps = 32
	var p color.Palette
	for i := 0; i < steps; i++ {
		v := uint8(255 * i / (steps - 1))
		p = append(p,
			color.RGBA{R: v, G: v, B: v, A: 255},   // Black to white.
			color.RGBA{R: 255, G: v, B: v, A: 255}, // Red to white.
			color.RGBA{R: v, A: 255},               // Black to red.
		)
	}
	return p
}

func line(x, y []float64, col color.Color) *plotter.Line {
	l, err := plotter.NewLine(slicesToXYs(x, y))
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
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

// addHarmonic adds the kth harmonic of the Fourier series of f to fFS. The
// values in x are spaced by dx and cover a domain of length l.
func addHarmonic(fFS, f, x []float64, k int, dx, l float64) {
	ct := make([]float64, len(x))
	st := make([]float64, len(x))
	for i, v := range x {
		st[i], ct[i] = math.Sincos(2 * math.Pi * float64(k) * v / l)
	}
	ak := floats.Dot(f, ct) * dx * 2 / l
	bk := floats.Dot(f, st) * dx * 2 / l
	floats.AddScaled(fFS, ak, ct)
	floats.AddScaled(fFS, bk, st)
}

func writeGIF(path string, g *gif.GIF) {
	f, err := os.Create(path)
	if err != nil {
		log.Fatal(err)
	}
	err = gif.EncodeAll(f, g)
	if err != nil {
		log.Fatal(err)
	}
	err = f.Close()
	if err != nil {
		log.Fatal(err)
	}
}
